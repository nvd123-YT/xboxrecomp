/**
 * Show the guest framebuffer in a window: the POSIX half of fb_present.c.
 *
 * fb_present.c is Win32 GDI and runs its window on a thread of its own. That
 * cannot work on macOS, where AppKit -- and so SDL's video and event pump --
 * only runs on the process main thread, and the guest would otherwise own
 * that thread for the whole run. So the shape is inverted here:
 *
 *   process main thread   SDL window, the one SDL event loop, the presents
 *   "guest-main" pthread  the boot sequence and the recompiled entry point
 *
 * A title opts in by handing its boot sequence to xbox_HostWindowMain()
 * from main(). With RECOMP_FB_WINDOW set (the same switch as the Win32
 * window) it opens the window, starts the guest on a pthread with at least
 * the main thread's stack and, on macOS, its QoS, and pumps events and
 * presents until the guest returns or the window is closed. Without it, or
 * with RECOMP_HEADLESS=1, no display, or SDL video failing, the guest runs
 * on the calling thread exactly as before.
 *
 * Frames come from the executor's flip (xbox_FramebufferWindowPresent, on
 * the executor's thread). The flip copies the finished surface into a free
 * slot of three and publishes it with an index swap under a mutex held for a
 * few instructions, so the executor never waits for the window and the
 * window never reads guest memory the rasteriser may be writing. The surface
 * format is the GDI window's: 640x480, bpp from pitch / 640, 2 = R5G6B5,
 * 4 = X8R8G8B8. Before the first flip the window reads the AvSetDisplayMode
 * surface directly, as the GDI window does, for a title that never flips.
 *
 * Closing the window ends the process: the window owns the main thread, and
 * lifted code cannot be stopped mid-flight. atexit handlers still run.
 *
 * Knobs: RECOMP_PRESENT_VSYNC=0 presents without waiting for the display;
 * RECOMP_WINDOW_SCALE=<n> sizes the window (default 2);
 * RECOMP_FULLSCREEN=1 starts in borderless desktop fullscreen.
 */
#if !defined(_WIN32)

#include <SDL.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "video_player.h"
#include "../kernel/save_state.h"
#include "keyboard_sdl.h"     /* src/input: keys into the pad stand-in */
#include "xinput_xbox.h"

extern ptrdiff_t xbox_GetMemoryOffset(void);

#define FB_W 640u
#define FB_H 480u

/* ── Handoff: three slots, one each for writer, reader and the ready frame ── */

struct fb_slot {
    uint8_t *px;
    size_t   cap;
    uint32_t bpp;
    uint32_t w, h;              /* pixels in px */
    uint32_t lw, lh;            /* logical size the title rendered at */
    int      rgba;              /* px is top-down RGBA8 from a GPU back end */
};

/* What the window takes from SDL, and gives back on every way out. */
#define FBWIN_SDL_SUBSYSTEMS \
    (SDL_INIT_VIDEO | SDL_INIT_EVENTS | SDL_INIT_GAMECONTROLLER)

static struct fb_slot  s_slot[3];
static int             s_back = 0, s_ready = 1, s_front = 2;
static uint64_t        s_ready_seq;          /* frames published */
static pthread_mutex_t s_lock = PTHREAD_MUTEX_INITIALIZER;
static volatile int    s_running;            /* window up: flips copy */
static Uint32          s_frame_event;        /* wakes the main loop */
static volatile int    s_wake_pending;
static volatile int    s_in_present;         /* executor inside Present */
static volatile uint32_t s_fb_va, s_fb_pitch; /* AvSetDisplayMode surface */
/* Set once an OpenGL (or other GPU) back end renders and presents whole
 * frames itself. The guest surface present below would otherwise publish a
 * 640x480 crop of a 1280x480 render and fight the back end for the window. */
static volatile int    s_rgba_owner;

/* Counted at the flip, read once a second for the title bar. */
static uint64_t s_flips;
static uint32_t s_frame_draws;

static uint64_t now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ull + (uint64_t)ts.tv_nsec / 1000000ull;
}

void xbox_FramebufferWindowSet(uint32_t fb_va, uint32_t pitch)
{
    s_fb_va = fb_va;
    if (pitch)
        s_fb_pitch = pitch;
}

/* ponytail: the SDL window shows the surface unscaled; 2x2 anti-aliased
 * surfaces (#162) come through at twice the height until it honours this. */
void xbox_FramebufferWindowSetAA(uint32_t sy) { (void)sy; }

/* The window is opened by xbox_HostWindowMain, on the main thread. */
void xbox_FramebufferWindowStart(void) {}

/* The back slot is filled: make it the ready one. An unshown ready frame is
 * overwritten (dropped), never waited for. */
static void publish(uint32_t bpp)
{
    s_slot[s_back].bpp = bpp;          /* only this thread touches s_back */
    pthread_mutex_lock(&s_lock);
    {
        int t = s_ready;
        s_ready = s_back;
        s_back = t;
        s_ready_seq++;
    }
    pthread_mutex_unlock(&s_lock);

    /* Wake the main loop, once per batch of frames it has not looked at. */
    if (!__atomic_exchange_n(&s_wake_pending, 1, __ATOMIC_ACQ_REL)) {
        SDL_Event ev;
        memset(&ev, 0, sizeof ev);
        ev.type = s_frame_event;
        /* Not queued (full, or filtered): clear the latch, or no frame
         * would wake the loop again before its timeout. */
        if (SDL_PushEvent(&ev) <= 0)
            __atomic_store_n(&s_wake_pending, 0, __ATOMIC_RELEASE);
    }
}

static void present_copy(uint32_t fb_va, uint32_t pitch)
{
    struct fb_slot *s = &s_slot[s_back];
    const uint8_t *src;
    uint32_t bpp = pitch / FB_W, y;
    size_t need;

    if (bpp != 2 && bpp != 4)
        return;
    need = (size_t)FB_W * FB_H * bpp;
    if (s->cap < need) {
        uint8_t *n = (uint8_t *)realloc(s->px, need);
        if (!n)
            return;
        s->px = n;
        s->cap = need;
    }
    src = (const uint8_t *)((uintptr_t)fb_va + xbox_GetMemoryOffset());
    for (y = 0; y < FB_H; y++)
        memcpy(s->px + (size_t)y * FB_W * bpp, src + (size_t)y * pitch,
               (size_t)FB_W * bpp);
    s->w = FB_W;
    s->h = FB_H;
    s->lw = FB_W;
    s->lh = FB_H;
    s->rgba = 0;
    publish(bpp);
}

/* A GPU back end's finished frame: top-down RGBA8, already the size the
 * title rendered at. Copied into a slot exactly as the guest surface path
 * does, so the window never reads a buffer the back end is still writing. */
void xbox_FramebufferWindowPresentRGBA(const uint8_t *rgba,
                                       uint32_t w, uint32_t h,
                                       uint32_t lw, uint32_t lh)
{
    struct fb_slot *s = &s_slot[s_back];
    size_t need;

    if (!lw || !lh) { lw = w; lh = h; }

    if (!__atomic_load_n(&s_running, __ATOMIC_SEQ_CST) || !rgba || !w || !h)
        return;
    __atomic_add_fetch(&s_in_present, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&s_running, __ATOMIC_SEQ_CST)) {
        need = (size_t)w * h * 4;
        if (s->cap < need) {
            uint8_t *n = (uint8_t *)realloc(s->px, need);
            if (n) {
                s->px = n;
                s->cap = need;
            } else {
                need = 0;
            }
        }
        if (need) {
            memcpy(s->px, rgba, need);
            s->bpp = 4;
            s->w = w;
            s->h = h;
            s->lw = lw;
            s->lh = lh;
            s->rgba = 1;
            publish(4);
        }
    }
    __atomic_sub_fetch(&s_in_present, 1, __ATOMIC_SEQ_CST);
}

void xbox_FramebufferWindowSetRGBAOwner(int on)
{
    __atomic_store_n(&s_rgba_owner, on ? 1 : 0, __ATOMIC_RELEASE);
}

/* Called by the pushbuffer executor when the title flips. */
void xbox_FramebufferWindowPresent(uint32_t fb_va, uint32_t pitch)
{
    if (__atomic_load_n(&s_rgba_owner, __ATOMIC_ACQUIRE))
        return;
    /* Dekker-style handshake with the close path: each side stores its own
     * flag and then loads the other's, all seq_cst, so either the window sees
     * this present in flight or this present sees the window closing. */
    if (!__atomic_load_n(&s_running, __ATOMIC_SEQ_CST) || !fb_va || !pitch)
        return;
    __atomic_add_fetch(&s_in_present, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&s_running, __ATOMIC_SEQ_CST))
        present_copy(fb_va, pitch);
    __atomic_sub_fetch(&s_in_present, 1, __ATOMIC_SEQ_CST);
}

/* Title bar: "<XBE title> | FPS: n | draws: n", as the GDI window shows it.
 * Written by the loader and the flip, read once a second by the main
 * thread; a torn read shows one stale value for a second. */
static char s_title[128] = "Xbox Recomp";

void xbox_FramebufferWindowSetTitle(const uint16_t *name, int max_chars)
{
    char buf[sizeof s_title];
    size_t o = 0;
    int i;

    /* UTF-16 (the certificate's title) to UTF-8 for SDL. BMP only: a lone
     * surrogate becomes '?'. */
    for (i = 0; i < max_chars && name[i]; i++) {
        uint32_t c = name[i];
        if (c >= 0xD800 && c <= 0xDFFF)
            c = '?';
        if (c < 0x80) {
            if (o + 1 >= sizeof buf) break;
            buf[o++] = (char)c;
        } else if (c < 0x800) {
            if (o + 2 >= sizeof buf) break;
            buf[o++] = (char)(0xC0 | (c >> 6));
            buf[o++] = (char)(0x80 | (c & 0x3F));
        } else {
            if (o + 3 >= sizeof buf) break;
            buf[o++] = (char)(0xE0 | (c >> 12));
            buf[o++] = (char)(0x80 | ((c >> 6) & 0x3F));
            buf[o++] = (char)(0x80 | (c & 0x3F));
        }
    }
    if (o) {
        buf[o] = 0;
        memcpy(s_title, buf, o + 1);
    }
}

void xbox_FramebufferWindowFrameStats(uint32_t draws)
{
    __atomic_add_fetch(&s_flips, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&s_frame_draws, draws, __ATOMIC_RELAXED);
}

/* 5x7 uppercase bitmap font: one byte per row, bit 4 is the left column.
 * MENU_CHARS names the glyphs in order. Only what a menu needs is here;
 * adding a glyph means adding its seven rows in the same place. */
#define MENU_CHARS " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:.,-/()+=<>[]_!?'"
static const unsigned char s_menu_font[][7] = {
   0b00000,
   0b00000,
   0b00000,
   0b00000,
   0b00000,
   0b00000,
   0b00000,
   0b01110,
   0b10001,
   0b10001,
   0b11111,
   0b10001,
   0b10001,
   0b10001,
   0b11110,
   0b10001,
   0b10001,
   0b11110,
   0b10001,
   0b10001,
   0b11110,
   0b01111,
   0b10000,
   0b10000,
   0b10000,
   0b10000,
   0b10000,
   0b01111,
   0b11110,
   0b10001,
   0b10001,
   0b10001,
   0b10001,
   0b10001,
   0b11110,
   0b11111,
   0b10000,
   0b10000,
   0b11110,
   0b10000,
   0b10000,
   0b11111,
   0b11111,
   0b10000,
   0b10000,
   0b11110,
   0b10000,
   0b10000,
   0b10000,
   0b01111,
   0b10000,
   0b10000,
   0b10111,
   0b10001,
   0b10001,
   0b01110,
   0b10001,
   0b10001,
   0b10001,
   0b11111,
   0b10001,
   0b10001,
   0b10001,
   0b11111,
   0b00100,
   0b00100,
   0b00100,
   0b00100,
   0b00100,
   0b11111,
   0b00111,
   0b00010,
   0b00010,
   0b00010,
   0b00010,
   0b10010,
   0b01100,
   0b10001,
   0b10010,
   0b10100,
   0b11000,
   0b10100,
   0b10010,
   0b10001,
   0b10000,
   0b10000,
   0b10000,
   0b10000,
   0b10000,
   0b10000,
   0b11111,
   0b10001,
   0b11011,
   0b10101,
   0b10101,
   0b10001,
   0b10001,
   0b10001,
   0b10001,
   0b11001,
   0b10101,
   0b10011,
   0b10001,
   0b10001,
   0b10001,
   0b01110,
   0b10001,
   0b10001,
   0b10001,
   0b10001,
   0b10001,
   0b01110,
   0b11110,
   0b10001,
   0b10001,
   0b11110,
   0b10000,
   0b10000,
   0b10000,
   0b01110,
   0b10001,
   0b10001,
   0b10001,
   0b10101,
   0b10010,
   0b01101,
   0b11110,
   0b10001,
   0b10001,
   0b11110,
   0b10100,
   0b10010,
   0b10001,
   0b01111,
   0b10000,
   0b10000,
   0b01110,
   0b00001,
   0b00001,
   0b11110,
   0b11111,
   0b00100,
   0b00100,
   0b00100,
   0b00100,
   0b00100,
   0b00100,
   0b10001,
   0b10001,
   0b10001,
   0b10001,
   0b10001,
   0b10001,
   0b01110,
   0b10001,
   0b10001,
   0b10001,
   0b10001,
   0b10001,
   0b01010,
   0b00100,
   0b10001,
   0b10001,
   0b10001,
   0b10101,
   0b10101,
   0b11011,
   0b10001,
   0b10001,
   0b10001,
   0b01010,
   0b00100,
   0b01010,
   0b10001,
   0b10001,
   0b10001,
   0b10001,
   0b01010,
   0b00100,
   0b00100,
   0b00100,
   0b00100,
   0b11111,
   0b00001,
   0b00010,
   0b00100,
   0b01000,
   0b10000,
   0b11111,
   0b01110,
   0b10001,
   0b10011,
   0b10101,
   0b11001,
   0b10001,
   0b01110,
   0b00100,
   0b01100,
   0b00100,
   0b00100,
   0b00100,
   0b00100,
   0b11111,
   0b01110,
   0b10001,
   0b00001,
   0b00010,
   0b00100,
   0b01000,
   0b11111,
   0b11111,
   0b00010,
   0b00100,
   0b00010,
   0b00001,
   0b10001,
   0b01110,
   0b00010,
   0b00110,
   0b01010,
   0b10010,
   0b11111,
   0b00010,
   0b00010,
   0b11111,
   0b10000,
   0b11110,
   0b00001,
   0b00001,
   0b10001,
   0b01110,
   0b00110,
   0b01000,
   0b10000,
   0b11110,
   0b10001,
   0b10001,
   0b01110,
   0b11111,
   0b00001,
   0b00010,
   0b00100,
   0b01000,
   0b01000,
   0b01000,
   0b01110,
   0b10001,
   0b10001,
   0b01110,
   0b10001,
   0b10001,
   0b01110,
   0b01110,
   0b10001,
   0b10001,
   0b01111,
   0b00001,
   0b00010,
   0b01100,
   0b00000,
   0b00100,
   0b00100,
   0b00000,
   0b00100,
   0b00100,
   0b00000,
   0b00000,
   0b00000,
   0b00000,
   0b00000,
   0b00000,
   0b01100,
   0b01100,
   0b00000,
   0b00000,
   0b00000,
   0b00000,
   0b01100,
   0b01100,
   0b01000,
   0b00000,
   0b00000,
   0b00000,
   0b11111,
   0b00000,
   0b00000,
   0b00000,
   0b00001,
   0b00010,
   0b00010,
   0b00100,
   0b01000,
   0b01000,
   0b10000,
   0b00100,
   0b01000,
   0b10000,
   0b10000,
   0b10000,
   0b01000,
   0b00100,
   0b00100,
   0b00010,
   0b00001,
   0b00001,
   0b00001,
   0b00010,
   0b00100,
   0b00000,
   0b00100,
   0b00100,
   0b11111,
   0b00100,
   0b00100,
   0b00000,
   0b00000,
   0b11111,
   0b00000,
   0b11111,
   0b00000,
   0b00000,
   0b00000,
   0b00010,
   0b00100,
   0b01000,
   0b10000,
   0b01000,
   0b00100,
   0b00010,
   0b01000,
   0b00100,
   0b00010,
   0b00001,
   0b00010,
   0b00100,
   0b01000,
   0b11111,
   0b10000,
   0b10000,
   0b10000,
   0b10000,
   0b10000,
   0b11111,
   0b11111,
   0b00001,
   0b00001,
   0b00001,
   0b00001,
   0b00001,
   0b11111,
   0b00000,
   0b00000,
   0b00000,
   0b00000,
   0b00000,
   0b00000,
   0b11111,
   0b00100,
   0b00100,
   0b00100,
   0b00100,
   0b00100,
   0b00000,
   0b00100,
   0b01110,
   0b10001,
   0b00001,
   0b00010,
   0b00100,
   0b00000,
   0b00100,
   0b00100,
   0b00100,
   0b00000,
   0b00000,
   0b00000,
   0b00000,
   0b00000,
};

/* ── Pause menu ──────────────────────────────────────────────────────────
 *
 * Esc opens a host-side overlay: resume, a controls table, display settings
 * and quit. It exists because the title's own pause menu assumes a pad and
 * because a recompilation shipped without any way to see or change what the
 * window is doing is not one anybody can use.
 *
 * While it is up the render back end waits in xbox_FramebufferWindowPauseGate
 * at its next flip, so the game does not keep running (or keep animating)
 * behind the panel. Host time still advances; a title that measures a frame
 * delta sees one long frame on resume, which is the same thing a debugger
 * pause gives it.
 */
#include "keyboard.h"            /* the key map, and xbox_InputKeysClear */

static volatile int s_menu_open;
static int s_menu_page;          /* 0 main, 1 controls, 2 settings */
static int s_menu_sel;
static int s_set_scale = 2;      /* window scale, 1..4 */
static int s_set_fullscreen;
static int s_set_vsync = 1;
static int s_set_linear = 1;     /* linear filtering when scaling the frame */
static int s_set_quit;
static int s_set_apply;          /* window/renderer need reconfiguring */
static int s_set_filter_dirty;

static pthread_mutex_t s_pause_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  s_pause_cond = PTHREAD_COND_INITIALIZER;

/* Called from the render back end's flip, on the guest's thread. */
void xbox_FramebufferWindowPauseGate(void)
{
    pthread_mutex_lock(&s_pause_lock);
    while (s_menu_open)
        pthread_cond_wait(&s_pause_cond, &s_pause_lock);
    pthread_mutex_unlock(&s_pause_lock);
}

static void menu_set_open(int on)
{
    pthread_mutex_lock(&s_pause_lock);
    s_menu_open = on;
    if (!on) {
        s_menu_page = 0;
        s_menu_sel = 0;
        pthread_cond_broadcast(&s_pause_cond);
    }
    pthread_mutex_unlock(&s_pause_lock);
    /* A key held when the menu opened must not stay held in the game. */
    xbox_InputKeysClear();
}

static void menu_glyphs(SDL_Renderer *ren, int x, int y, int scale,
                        const char *s, uint8_t r, uint8_t g, uint8_t b)
{
    SDL_SetRenderDrawColor(ren, r, g, b, 255);
    for (; *s; s++) {
        char c = *s;
        const char *at;
        int gi, row, col;
        if (c >= 'a' && c <= 'z')
            c = (char)(c - 'a' + 'A');
        at = strchr(MENU_CHARS, c);
        gi = at ? (int)(at - MENU_CHARS) : 0;
        for (row = 0; row < 7; row++) {
            unsigned bits = s_menu_font[gi][row];
            for (col = 0; col < 5; col++) {
                if (bits & (1u << (4 - col))) {
                    SDL_Rect q = { x + col * scale, y + row * scale, scale, scale };
                    SDL_RenderFillRect(ren, &q);
                }
            }
        }
        x += 6 * scale;
    }
}

static int menu_text_w(const char *s, int scale)
{
    return (int)strlen(s) * 6 * scale;
}

static void menu_box(SDL_Renderer *ren, int x, int y, int w, int h,
                     uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
    SDL_Rect q = { x, y, w, h };
    SDL_SetRenderDrawColor(ren, r, g, b, a);
    SDL_RenderFillRect(ren, &q);
}

static void menu_shadow_text(SDL_Renderer *ren, int x, int y, int scale,
                             const char *s)
{
    menu_glyphs(ren, x + scale, y + scale, scale, s, 0, 0, 0);
    menu_glyphs(ren, x, y, scale, s, 255, 235, 120);
}

/* RECOMP_WINDOW_SHOT=<file>: write what the window actually shows -- the
 * frame after the renderer and the menu on top of it -- as a BMP. The GPU dump
 * answers what the back end drew; this answers what a person sees, which is
 * the only way to check an overlay without a screen recorder. */
static void window_shot(SDL_Renderer *ren)
{
    const char *path = getenv("RECOMP_WINDOW_SHOT");
    int w = 0, h = 0;
    uint8_t *px;
    uint32_t x, y, row_bytes, pad, filesz;
    uint8_t hdr[54];
    FILE *f;

    if (!path || !*path)
        return;
    if (SDL_GetRendererOutputSize(ren, &w, &h) != 0 || w <= 0 || h <= 0)
        return;
    px = (uint8_t *)malloc((size_t)w * h * 4);
    if (!px)
        return;
    if (SDL_RenderReadPixels(ren, NULL, SDL_PIXELFORMAT_ABGR8888, px,
                             w * 4) != 0) {
        free(px);
        return;
    }
    row_bytes = (uint32_t)w * 3;
    pad = (4 - (row_bytes & 3)) & 3;
    filesz = 54 + (row_bytes + pad) * (uint32_t)h;
    f = fopen(path, "wb");
    if (f) {
        memset(hdr, 0, sizeof hdr);
        hdr[0] = 'B'; hdr[1] = 'M';
        memcpy(hdr + 2, &filesz, 4); hdr[10] = 54; hdr[14] = 40;
        memcpy(hdr + 18, &w, 4); memcpy(hdr + 22, &h, 4);
        hdr[26] = 1; hdr[28] = 24;
        fwrite(hdr, 1, sizeof hdr, f);
        for (y = (uint32_t)h; y-- > 0; ) {
            const uint8_t *row = px + (size_t)y * w * 4;
            for (x = 0; x < (uint32_t)w; x++) {
                uint8_t bgr[3] = { row[x*4+2], row[x*4+1], row[x*4] };
                fwrite(bgr, 1, 3, f);
            }
            if (pad) { static const uint8_t z[3]; fwrite(z, 1, pad, f); }
        }
        fclose(f);
    }
    free(px);
}

static void menu_draw(SDL_Renderer *ren, uint32_t lw, uint32_t lh)
{
    static const char *main_items[] = {
        "Resume", "Controls", "Settings", "Quit To Desktop"
    };
    static const char *set_items[] = {
        "Window Scale", "Fullscreen", "VSync", "Texture Filter", "Back"
    };
    int panel_w, panel_h, px, py, i, cx;

    if (!s_menu_open)
        return;

    SDL_SetRenderDrawBlendMode(ren, SDL_BLENDMODE_BLEND);
    menu_box(ren, 0, 0, (int)lw, (int)lh, 0, 0, 0, 190);

    panel_w = (int)lw - 48;
    if (panel_w > 560)
        panel_w = 560;
    panel_h = s_menu_page == 1 ? (int)lh - 40 : 330;
    if (panel_h > (int)lh - 24)
        panel_h = (int)lh - 24;
    px = ((int)lw - panel_w) / 2;
    py = ((int)lh - panel_h) / 2;

    menu_box(ren, px, py, panel_w, panel_h, 22, 32, 58, 235);
    menu_box(ren, px, py, panel_w, 3, 255, 200, 40, 255);
    menu_box(ren, px, py + panel_h - 3, panel_w, 3, 255, 200, 40, 255);
    cx = (int)lw / 2;

    if (s_menu_page == 0) {
        const char *title = "PAUSED";
        menu_shadow_text(ren, cx - menu_text_w(title, 3) / 2, py + 22, 3, title);
        for (i = 0; i < 4; i++) {
            int y = py + 92 + i * 40;
            int x = cx - menu_text_w(main_items[i], 2) / 2;
            if (i == s_menu_sel) {
                menu_box(ren, x - 18, y - 6, menu_text_w(main_items[i], 2) + 36,
                         26, 255, 200, 40, 70);
                menu_box(ren, x - 14, y + 2, 8, 8, 255, 200, 40, 255);
            }
            menu_glyphs(ren, x, y, 2, main_items[i], 255, 255, 255);
        }
        menu_glyphs(ren, px + 18, py + panel_h - 26, 1,
                    "UP/DOWN SELECT   ENTER CHOOSE   ESC RESUME",
                    170, 185, 210);
    } else if (s_menu_page == 1) {
        const char *title = "CONTROLS";
        menu_shadow_text(ren, cx - menu_text_w(title, 2) / 2, py + 14, 2, title);
        for (i = 0; i < (int)xbox_key_map_count; i++) {
            const xbox_key_row *r = &xbox_key_map[i];
            int col = i / 12, row = i % 12;
            int x = px + 16 + col * (panel_w / 2);
            int y = py + 48 + row * 18;
            menu_glyphs(ren, x, y, 1, r->keys, 255, 255, 255);
            menu_glyphs(ren, x + 104, y, 1, r->guest, 160, 220, 160);
        }
        menu_glyphs(ren, cx - menu_text_w("ENTER OR ESC: BACK", 1) / 2,
                    py + panel_h - 20, 1, "ENTER OR ESC: BACK", 170, 185, 210);
    } else {
        const char *title = "SETTINGS";
        char value[64];
        menu_shadow_text(ren, cx - menu_text_w(title, 2) / 2, py + 18, 2, title);
        for (i = 0; i < 5; i++) {
            int y = py + 84 + i * 38;
            int x = px + 46;
            if (i == s_menu_sel) {
                menu_box(ren, px + 22, y - 6, panel_w - 44, 26, 255, 200, 40, 70);
                menu_box(ren, px + 30, y + 2, 8, 8, 255, 200, 40, 255);
            }
            menu_glyphs(ren, x, y, 2, set_items[i], 255, 255, 255);
        }
        snprintf(value, sizeof value, "%dX", s_set_scale);
        menu_glyphs(ren, px + panel_w - 70 - menu_text_w(value, 2),
                    py + 84, 2, value, 160, 220, 255);
        menu_glyphs(ren, px + panel_w - 70 - menu_text_w(s_set_fullscreen ? "ON" : "OFF", 2),
                    py + 122, 2, s_set_fullscreen ? "ON" : "OFF", 160, 220, 255);
        menu_glyphs(ren, px + panel_w - 70 - menu_text_w(s_set_vsync ? "ON" : "OFF", 2),
                    py + 160, 2, s_set_vsync ? "ON" : "OFF", 160, 220, 255);
        menu_glyphs(ren, px + panel_w - 70 - menu_text_w(s_set_linear ? "LINEAR" : "NEAREST", 2),
                    py + 198, 2, s_set_linear ? "LINEAR" : "NEAREST", 160, 220, 255);
        menu_glyphs(ren, cx - menu_text_w("UP/DOWN SELECT   LEFT/RIGHT CHANGE   ESC BACK", 1) / 2,
                    py + panel_h - 20, 1,
                    "UP/DOWN SELECT   LEFT/RIGHT CHANGE   ESC BACK", 170, 185, 210);
    }
}

/* SDL key event for the open menu. Returns 1 when it was consumed. */
static int menu_key(const SDL_Event *ev)
{
    int k = ev->key.keysym.sym;

    if (ev->type != SDL_KEYDOWN)
        return 1;               /* swallow releases while the menu is up */
    if (ev->key.repeat)
        return 1;

    if (s_menu_page == 1) {     /* controls: any acknowledge goes back */
        if (k == SDLK_ESCAPE || k == SDLK_RETURN || k == SDLK_KP_ENTER
                || k == SDLK_BACKSPACE || k == SDLK_SPACE) {
            s_menu_page = 0;
            s_menu_sel = 1;
        }
        return 1;
    }

    if (s_menu_page == 0) {
        if (k == SDLK_UP)
            s_menu_sel = (s_menu_sel + 3) % 4;
        else if (k == SDLK_DOWN)
            s_menu_sel = (s_menu_sel + 1) % 4;
        else if (k == SDLK_ESCAPE)
            menu_set_open(0);
        else if (k == SDLK_RETURN || k == SDLK_KP_ENTER || k == SDLK_SPACE) {
            switch (s_menu_sel) {
            case 0: menu_set_open(0); break;
            case 1: s_menu_page = 1; break;
            case 2: s_menu_page = 2; s_menu_sel = 0; break;
            case 3: s_set_quit = 1; break;
            }
        }
        return 1;
    }

    /* settings */
    if (k == SDLK_ESCAPE) {
        s_menu_page = 0;
        s_menu_sel = 2;
    } else if (k == SDLK_UP) {
        s_menu_sel = (s_menu_sel + 4) % 5;
    } else if (k == SDLK_DOWN) {
        s_menu_sel = (s_menu_sel + 1) % 5;
    } else if (k == SDLK_LEFT || k == SDLK_RIGHT) {
        int d = k == SDLK_RIGHT ? 1 : -1;
        switch (s_menu_sel) {
        case 0:
            s_set_scale += d;
            if (s_set_scale < 1) s_set_scale = 1;
            if (s_set_scale > 12) s_set_scale = 12;
            s_set_apply = 1;
            break;
        case 1: s_set_fullscreen = !s_set_fullscreen; s_set_apply = 1; break;
        case 2: s_set_vsync = !s_set_vsync; s_set_apply = 1; break;
        case 3: s_set_linear = !s_set_linear; s_set_filter_dirty = 1; break;
        }
    } else if (k == SDLK_RETURN || k == SDLK_KP_ENTER || k == SDLK_SPACE) {
        switch (s_menu_sel) {
        case 0: case 1: case 2:
            if (s_menu_sel == 0) { s_set_scale = s_set_scale % 12 + 1; s_set_apply = 1; }
            else if (s_menu_sel == 1) { s_set_fullscreen = !s_set_fullscreen; s_set_apply = 1; }
            else { s_set_vsync = !s_set_vsync; s_set_apply = 1; }
            break;
        case 3: s_set_linear = !s_set_linear; s_set_filter_dirty = 1; break;
        case 4: s_menu_page = 0; s_menu_sel = 2; break;
        }
    }
    return 1;
}

/* ── The guest thread ─────────────────────────────────────────────────── */

static int (*s_guest_main)(void);
static volatile int s_guest_rc;
static Uint32 s_guest_done_event;

static void *guest_thread(void *arg)
{
    SDL_Event ev;

    (void)arg;
    fprintf(stderr, "  [THREAD] guest main: host id %lu\n",
            (unsigned long)GetCurrentThreadId());
    s_guest_rc = s_guest_main();
    memset(&ev, 0, sizeof ev);
    ev.type = s_guest_done_event;
    SDL_PushEvent(&ev);
    return NULL;
}

static int start_guest(void)
{
    pthread_attr_t attr;
    pthread_t th;
    struct rlimit rl;
    size_t stack = 64u << 20;
    int rc;

    /* At least the main thread's stack (8 MB by default), and generously
     * more: lifted code recurses on the native stack. */
    if (getrlimit(RLIMIT_STACK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY
            && rl.rlim_cur > stack)
        stack = (size_t)rl.rlim_cur;

    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, stack);
#if defined(__APPLE__)
    /* Same scheduling class as the thread it replaces, so moving the guest
     * off the main thread does not move it to the efficiency cores. */
    {
        qos_class_t qos;
        int rel;
        if (pthread_get_qos_class_np(pthread_self(), &qos, &rel) == 0
                && qos != QOS_CLASS_UNSPECIFIED)
            pthread_attr_set_qos_class_np(&attr, qos, rel);
    }
#endif
    rc = pthread_create(&th, &attr, guest_thread, NULL);
    pthread_attr_destroy(&attr);
    if (rc != 0)
        return 0;
    pthread_detach(th);
    return 1;
}

/* ── The window, on the process main thread ───────────────────────────── */

static int env_on(const char *name)
{
    const char *e = getenv(name);
    return e && *e && *e != '0';
}

int xbox_HostWindowMain(int (*guest_main)(void))
{
    SDL_Window *win;
    SDL_Renderer *ren;
    SDL_Texture *tex = NULL;
    uint32_t tex_bpp = 0, tex_w = 0, tex_h = 0, tex_rgba = 2;
    uint32_t logical_w = FB_W, logical_h = FB_H;
    uint64_t shown_seq = 0, t_title = 0, flips_title = 0;
    const char *e;
    int vsync, scale, quit = 0, guest_done = 0, dirty = 1;

    /* Ctrl-C and SIGTERM keep their default meaning; SDL would turn them
     * into an SDL_QUIT that a headless run never reads. Set before the
     * headless return: audio and input start SDL subsystems there too. */
    SDL_SetHint(SDL_HINT_NO_SIGNAL_HANDLERS, "1");
    if (!env_on("RECOMP_FB_WINDOW") || env_on("RECOMP_HEADLESS"))
        return guest_main();

    e = getenv("RECOMP_PRESENT_VSYNC");
    vsync = !e || env_on("RECOMP_PRESENT_VSYNC");
    s_set_vsync = vsync;
    e = getenv("RECOMP_WINDOW_SCALE");
    scale = e ? atoi(e) : 2;
    if (scale < 1 || scale > 12)
        scale = 2;
    s_set_scale = scale;

    /* RECOMP_WINDOW_W/H: explicit window size in pixels (up to 8K and
     * beyond), overriding the integer scale. The renderer keeps the
     * 640x480 logical size, so SDL scales the frame to fit. */
    {
        const char *ew = getenv("RECOMP_WINDOW_W"), *eh = getenv("RECOMP_WINDOW_H");
        if (ew && eh) {
            int ww = atoi(ew), hh = atoi(eh);
            if (ww >= 320 && hh >= 240) {
                s_set_scale = 0;    /* explicit size: no integer scale */
                (void)ww; (void)hh;
            }
        }
    }
    SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY,
                env_on("RECOMP_SCALE_LINEAR") ? "linear" : "nearest");
    if (SDL_Init(FBWIN_SDL_SUBSYSTEMS) != 0) {
        fprintf(stderr, "  [FBWIN] SDL video unavailable (%s); running headless\n",
                SDL_GetError());
        return guest_main();
    }
    /* Honor the same fullscreen environment setting as the Windows presenter. */
    Uint32 window_flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI;
    if (env_on("RECOMP_FULLSCREEN"))
        window_flags |= SDL_WINDOW_FULLSCREEN_DESKTOP;

    {
        const char *ew = getenv("RECOMP_WINDOW_W"), *eh = getenv("RECOMP_WINDOW_H");
        int ww = (ew && eh) ? atoi(ew) : 0, hh = (ew && eh) ? atoi(eh) : 0;
        if (ww < 320 || hh < 240) { ww = (int)FB_W * scale; hh = (int)FB_H * scale; }
        win = SDL_CreateWindow(s_title, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                               ww, hh, window_flags);
    }
    ren = win ? SDL_CreateRenderer(win, -1,
                                   vsync ? SDL_RENDERER_PRESENTVSYNC : 0)
              : NULL;
    if (!ren) {
        fprintf(stderr, "  [FBWIN] SDL window/renderer failed (%s); running headless\n",
                SDL_GetError());
        if (win)
            SDL_DestroyWindow(win);
        SDL_QuitSubSystem(FBWIN_SDL_SUBSYSTEMS);
        return guest_main();
    }
    SDL_RenderSetLogicalSize(ren, (int)FB_W, (int)FB_H);
    {
        SDL_RendererInfo ri;
        if (SDL_GetRendererInfo(ren, &ri) == 0)
            fprintf(stderr, "  [FBWIN] framebuffer window open (%ux%u, SDL %s renderer,"
                    " vsync %s); guest runs on a pthread\n",
                    FB_W, FB_H, ri.name, vsync ? "on" : "off");
    }

    s_guest_done_event = SDL_RegisterEvents(2);
    if (s_guest_done_event == (Uint32)-1) {
        fprintf(stderr, "  [FBWIN] SDL_RegisterEvents failed; running headless\n");
        SDL_DestroyRenderer(ren);
        SDL_DestroyWindow(win);
        SDL_QuitSubSystem(FBWIN_SDL_SUBSYSTEMS);
        return guest_main();
    }
    s_frame_event = s_guest_done_event + 1;
    s_guest_main = guest_main;
    /* This thread pumps SDL events from here on, which also updates the
     * game controllers; the input layer then only reads them. */
    xbox_InputSetMainPump(1);
    xbox_InputSdlInit();
    s_running = 1;
    if (!start_guest()) {
        fprintf(stderr, "  [FBWIN] cannot start the guest thread; running headless\n");
        s_running = 0;
        xbox_InputSetMainPump(0);
        SDL_DestroyRenderer(ren);
        SDL_DestroyWindow(win);
        SDL_QuitSubSystem(FBWIN_SDL_SUBSYSTEMS);
        return guest_main();
    }

    while (!quit && !guest_done) {
        SDL_Event ev;
        uint64_t seq, now;
        const uint8_t *px = NULL;
        uint32_t bpp = 0, pitch = 0, pw = FB_W, ph = FB_H, rgba = 0;
        uint32_t lw = FB_W, lh = FB_H;

        /* Before the first flip, poll at the display rate: the window then
         * reads the display surface itself. After, the flip's event wakes
         * the loop. */
        if (SDL_WaitEventTimeout(&ev, (shown_seq && !s_menu_open) ? 100 : 16)) {
            do {
                /* Save-state hotkeys: F5 save, F9 load, F6 rewind step,
                 * F8 toggle rewind recording. Handled here (presenter
                 * thread); the snapshot parks the emulation threads. */
                if (ev.type == SDL_KEYDOWN && !ev.key.repeat) {
                    int handled = 1;
                    switch (ev.key.keysym.sym) {
                    case SDLK_F5: xbox_SaveStateSave(NULL); break;
                    case SDLK_F9: xbox_SaveStateLoad(NULL); break;
                    case SDLK_F6: xbox_RewindStepBack(); break;
                    case SDLK_F8:
                        xbox_RewindSetEnabled(!xbox_RewindEnabled());
                        fprintf(stderr, "  [STATE] rewind recording %s\n",
                                xbox_RewindEnabled() ? "on" : "off");
                        break;
                    default: handled = 0; break;
                    }
                    if (handled) {
                        dirty = 1;
                        continue;
                    }
                }
                if (s_menu_open) {
                    if (ev.type == SDL_KEYDOWN || ev.type == SDL_KEYUP)
                        menu_key(&ev);
                    else if (ev.type == SDL_WINDOWEVENT
                             && ev.window.event == SDL_WINDOWEVENT_FOCUS_LOST)
                        xbox_InputKeysClear();
                } else if (ev.type == SDL_KEYDOWN && !ev.key.repeat
                           && ev.key.keysym.sym == SDLK_ESCAPE) {
                    s_menu_page = 0;
                    s_menu_sel = 0;
                    menu_set_open(1);
                } else {
                    /* Keys for the pad stand-in, and the window events that
                     * release them; it only reads the event. */
                    xbox_InputSdlEvent(&ev);
                }
                if (ev.type == SDL_QUIT)
                    quit = 1;
                else if (ev.type == s_guest_done_event)
                    guest_done = 1;
                else if (ev.type == s_frame_event)
                    __atomic_store_n(&s_wake_pending, 0, __ATOMIC_RELEASE);
                else if (ev.type == SDL_WINDOWEVENT
                         && (ev.window.event == SDL_WINDOWEVENT_EXPOSED
                             || ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED))
                    dirty = 1;
                if (s_menu_open || ev.type == SDL_KEYDOWN || ev.type == SDL_KEYUP)
                    dirty = 1;
            } while (SDL_PollEvent(&ev));
        }

        xbox_RewindTick();
        {
            /* RECOMP_STATE_TEST=<flip>: save at that flip, load 600 flips
             * later -- exercises park/copy/restore without a keyboard. */
            static const char *st = (const char *)-1;
            static int stage;
            if (st == (const char *)-1)
                st = getenv("RECOMP_STATE_TEST");
            if (st && *st) {
                unsigned long at = strtoul(st, NULL, 10);
                if (!stage && s_flips >= at) {
                    stage = 1;
                    fprintf(stderr, "  [STATE] autotest save at flip %llu\n",
                            (unsigned long long)s_flips);
                    xbox_SaveStateSave(NULL);
                } else if (stage == 1 && s_flips >= at + 600) {
                    stage = 2;
                    fprintf(stderr, "  [STATE] autotest load at flip %llu\n",
                            (unsigned long long)s_flips);
                    xbox_SaveStateLoad(NULL);
                }
            }
        }

        /* Display settings changed in the menu: resize the window and, for
         * vsync, make a renderer with the new present mode. A texture belongs
         * to one renderer, so it is dropped with the old one. */
        if (s_set_apply) {
            s_set_apply = 0;
            if (s_set_fullscreen) {
                SDL_SetWindowFullscreen(win, SDL_WINDOW_FULLSCREEN_DESKTOP);
            } else {
                SDL_SetWindowFullscreen(win, 0);
                SDL_SetWindowSize(win,
                                  (int)((logical_w ? logical_w : FB_W) * (uint32_t)s_set_scale),
                                  (int)((logical_h ? logical_h : FB_H) * (uint32_t)s_set_scale));
            }
            if (tex) { SDL_DestroyTexture(tex); tex = NULL; }
            SDL_DestroyRenderer(ren);
            ren = SDL_CreateRenderer(win, -1,
                    s_set_vsync ? SDL_RENDERER_PRESENTVSYNC : 0);
            if (!ren) {
                s_set_vsync = 0;
                ren = SDL_CreateRenderer(win, -1, 0);
            }
            if (ren)
                SDL_RenderSetLogicalSize(ren, (int)(logical_w ? logical_w : FB_W),
                                         (int)(logical_h ? logical_h : FB_H));
            tex_bpp = 0;
            tex_rgba = 2;
            s_set_filter_dirty = 1;
            dirty = 1;
        }
        if (s_set_quit)
            quit = 1;

        pthread_mutex_lock(&s_lock);
        seq = s_ready_seq;
        if (seq != shown_seq) {
            int t = s_front;
            s_front = s_ready;
            s_ready = t;
        }
        pthread_mutex_unlock(&s_lock);

        if (seq != shown_seq) {
            shown_seq = seq;
            px = s_slot[s_front].px;
            bpp = s_slot[s_front].bpp;
            rgba = (uint32_t)s_slot[s_front].rgba;
            pw = s_slot[s_front].w ? s_slot[s_front].w : FB_W;
            ph = s_slot[s_front].h ? s_slot[s_front].h : FB_H;
            lw = s_slot[s_front].lw ? s_slot[s_front].lw : pw;
            lh = s_slot[s_front].lh ? s_slot[s_front].lh : ph;
            pitch = pw * bpp;
        } else if (!shown_seq && s_fb_va && s_fb_pitch) {
            /* No flip yet: the display surface, as the GDI window reads it. */
            bpp = s_fb_pitch / FB_W;
            pitch = s_fb_pitch;
            if (bpp == 2 || bpp == 4)
                px = (const uint8_t *)((uintptr_t)s_fb_va + xbox_GetMemoryOffset());
        }
        if (px && (lw != logical_w || lh != logical_h)) {
            SDL_RenderSetLogicalSize(ren, (int)lw, (int)lh);
            logical_w = lw;
            logical_h = lh;
            dirty = 1;
        }
        if (px) {
            if (!tex || bpp != tex_bpp || rgba != tex_rgba
                    || pw != tex_w || ph != tex_h) {
                if (tex)
                    SDL_DestroyTexture(tex);
                tex = SDL_CreateTexture(ren,
                                        rgba ? SDL_PIXELFORMAT_ABGR8888
                                             : bpp == 4 ? SDL_PIXELFORMAT_RGB888
                                                        : SDL_PIXELFORMAT_RGB565,
                                        SDL_TEXTUREACCESS_STREAMING,
                                        (int)pw, (int)ph);
                tex_bpp = bpp;
                tex_w = pw;
                tex_h = ph;
                tex_rgba = rgba;
                s_set_filter_dirty = 1;
            }
            if (tex && s_set_filter_dirty) {
                SDL_SetTextureScaleMode(tex, s_set_linear
                                             ? SDL_ScaleModeLinear
                                             : SDL_ScaleModeNearest);
                s_set_filter_dirty = 0;
            }
            if (tex)
                SDL_UpdateTexture(tex, NULL, px, (int)pitch);
            dirty = 1;
        }
        if (dirty) {
            dirty = 0;
            SDL_SetRenderDrawColor(ren, 0, 0, 0, 255);
            SDL_RenderClear(ren);
            if (tex)
                SDL_RenderCopy(ren, tex, NULL, NULL);
            menu_draw(ren, logical_w ? logical_w : FB_W,
                      logical_h ? logical_h : FB_H);
            /* The shot is taken from the renderer's back buffer, before the
             * present: the same pixels the present is about to show. */
            window_shot(ren);
            SDL_RenderPresent(ren);
        }

        now = now_ms();
        if (now - t_title >= 1000) {
            uint64_t f = __atomic_load_n(&s_flips, __ATOMIC_RELAXED);
            char tb[192];
            snprintf(tb, sizeof tb, "%s | FPS: %.1f | draws: %u", s_title,
                     t_title ? (double)(f - flips_title) * 1000.0 / (double)(now - t_title)
                             : 0.0,
                     (unsigned)__atomic_load_n(&s_frame_draws, __ATOMIC_RELAXED));
            SDL_SetWindowTitle(win, tb);
            t_title = now;
            flips_title = f;
        }
    }

    /* A guest parked in the pause gate must not be left there while the
     * window's SDL objects are destroyed. */
    if (s_menu_open)
        menu_set_open(0);

    /* No present may be mid-publish (it pushes an SDL event) once SDL goes. */
    __atomic_store_n(&s_running, 0, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&s_in_present, __ATOMIC_SEQ_CST))
        sched_yield();
    fprintf(stderr, "  [FBWIN] %s\n", quit ? "window closed" : "guest returned");
    fflush(stdout);
    fflush(stderr);

    /* Window and renderer go first, on this thread as AppKit wants. SDL_Quit
     * is only safe once nothing else uses SDL: the USB and guest threads read
     * the game controllers, so with one open SDL stays up and exit()
     * reclaims it. The main-pump flag stays set, so those threads do not
     * start calling SDL_GameControllerUpdate while SDL goes down. */
    if (tex)
        SDL_DestroyTexture(tex);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    if (!xbox_InputAnyOpen())
        SDL_Quit();
    else
        SDL_QuitSubSystem(FBWIN_SDL_SUBSYSTEMS);
    if (quit)
        exit(0);
    return s_guest_rc;
}

#endif /* !_WIN32 */
