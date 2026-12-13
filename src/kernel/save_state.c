/*
 * Save states and rewind. See save_state.h.
 *
 * Platform sleep/interlocked names follow the rest of the kernel
 * (Win32 API, shimmed on POSIX hosts).
 */
#include "save_state.h"
#include "xbox_memory_layout.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#endif

#include "kernel.h"   /* Sleep/Interlocked* shims and types on POSIX */
#ifndef _WIN32
#include <pthread.h>
#include <signal.h>
#endif

static volatile LONG g_paused;
static volatile LONG g_registered;
static volatile LONG g_parked;

/* Per-thread guest register capture. A RAM-only snapshot is torn:
 * threads resume at their current PCs with stacks reverted under
 * them and crash. Capturing each thread's simulated registers
 * (TLS) when it parks, and restoring them as it unparks after a
 * load, makes the resume consistent with the restored RAM at the
 * park point (a kernel-call boundary, where this is sound). */
typedef struct {
    uint32_t tid;
    const char *role;
#ifndef _WIN32
    pthread_t self;
#endif
    volatile LONG state;    /* 0 running, 1 counted as parked */
    volatile LONG sig_parked;
    int valid;              /* regs[] holds a capture */
    int restore_pending;
    uint32_t regs[9];       /* eax ecx edx ebx esi edi esp ebp fs_base */
    uint32_t restore_regs[9];
} ThreadSlot;

#define MAX_THREAD_SLOTS 64
static ThreadSlot g_slots[MAX_THREAD_SLOTS];
static volatile LONG g_next_slot;
static RECOMP_TLS int s_my_slot = -1;

extern RECOMP_TLS uint32_t g_eax, g_ecx, g_edx, g_esp;
extern RECOMP_TLS uint32_t g_ebx, g_esi, g_edi, g_ebp, g_fs_base;

static ThreadSlot *my_slot(void)
{
    if (s_my_slot < 0) {
        LONG idx = InterlockedIncrement(&g_next_slot) - 1;
        if (idx >= MAX_THREAD_SLOTS)
            return NULL;
        s_my_slot = (int)idx;
        memset(&g_slots[idx], 0, sizeof g_slots[idx]);
        g_slots[idx].tid = (uint32_t)GetCurrentThreadId();
#ifndef _WIN32
        g_slots[idx].self = pthread_self();
#endif
    }
    return &g_slots[s_my_slot];
}

static void capture_regs(ThreadSlot *sl)
{
    sl->regs[0] = g_eax; sl->regs[1] = g_ecx; sl->regs[2] = g_edx;
    sl->regs[3] = g_ebx; sl->regs[4] = g_esi; sl->regs[5] = g_edi;
    sl->regs[6] = g_esp; sl->regs[7] = g_ebp; sl->regs[8] = g_fs_base;
    sl->valid = 1;
}

static void apply_regs(const uint32_t r[9])
{
    g_eax = r[0]; g_ecx = r[1]; g_edx = r[2];
    g_ebx = r[3]; g_esi = r[4]; g_edi = r[5];
    g_esp = r[6]; g_ebp = r[7]; g_fs_base = r[8];
}

#ifndef _WIN32
/* Guest threads can exit via PsTerminateSystemThread without
 * returning through their wrapper, leaving a stale slot whose
 * thread will never park -- snapshots then refuse forever.
 * A pthread-key destructor clears the slot on ANY exit path. */
static pthread_key_t g_slot_key;
static pthread_once_t g_slot_key_once = PTHREAD_ONCE_INIT;

static void slot_destructor(void *p)
{
    ThreadSlot *sl = (ThreadSlot *)p;
    if (sl) {
        sl->tid = 0;
        sl->role = NULL;
        sl->valid = 0;
        sl->restore_pending = 0;
        if (InterlockedDecrement(&g_registered) < 0)
            InterlockedIncrement(&g_registered);
    }
}

static void slot_key_init(void)
{
    pthread_key_create(&g_slot_key, slot_destructor);
}
#endif


#ifndef _WIN32
/* Signal parking for threads that never reach a cooperative park
 * point (guest workers spinning in recompiled code on RAM flags).
 * SIGUSR1 interrupts the thread wherever it is: the handler
 * captures its TLS guest registers, counts it parked, and sleeps
 * in sigsuspend until SIGUSR2 (or the pause flag clearing via a
 * wakeup signal at release). On resume it applies staged register
 * restores (load path) and returns via sigreturn, so guest code
 * continues at the interrupted PC with restored registers + RAM:
 * consistent, because the capture point and resume point are the
 * same PC. Cooperative park points remain the fast path; signals
 * only chase the threads that did not park on their own. */
static void park_wake_handler(int sig) { (void)sig; }

static void park_signal_handler(int sig)
{
    ThreadSlot *sl;
    sigset_t mask;
    (void)sig;
    if (s_my_slot < 0)
        return;
    sl = &g_slots[s_my_slot];
    if (InterlockedCompareExchange(&sl->state, 1, 0) != 0)
        return;                     /* already counted (cooperative) */
    capture_regs(sl);
    sl->sig_parked = 1;
    InterlockedIncrement(&g_parked);
    sigemptyset(&mask);
    sigaddset(&mask, SIGUSR1);      /* no re-entry while suspended */
    while (g_paused)
        sigsuspend(&mask);
    if (sl->restore_pending) {
        sl->restore_pending = 0;
        apply_regs(sl->restore_regs);
    }
    sl->sig_parked = 0;
    InterlockedExchange(&sl->state, 0);
    InterlockedDecrement(&g_parked);
}

static void park_handlers_install(void)
{
    static volatile LONG done;
    struct sigaction sa;
    if (InterlockedExchange(&done, 1) == 1)
        return;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = park_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    sigaction(SIGUSR1, &sa, NULL);
    sa.sa_handler = park_wake_handler;
    sa.sa_flags = 0;
    sigaction(SIGUSR2, &sa, NULL);
}
#endif /* !_WIN32 */

void xbox_EmuRegisterThread(const char *role)
{
    ThreadSlot *sl;
#ifndef _WIN32
    pthread_once(&g_slot_key_once, slot_key_init);
#endif
#ifndef _WIN32
    park_handlers_install();
    {
        /* Some host thread pools create threads with most signals
         * blocked; the park signal must be deliverable. */
        sigset_t set;
        sigemptyset(&set);
        sigaddset(&set, SIGUSR1);
        sigaddset(&set, SIGUSR2);
        pthread_sigmask(SIG_UNBLOCK, &set, NULL);
    }
#endif
    sl = my_slot();
    if (sl && !sl->role)
        sl->role = role;
#ifndef _WIN32
    if (sl)
        pthread_setspecific(g_slot_key, sl);
#endif
    InterlockedIncrement(&g_registered);
}

void xbox_EmuUnregisterThread(void)
{
#ifndef _WIN32
    pthread_setspecific(g_slot_key, NULL);   /* destructor must not double-count */
#endif
    if (s_my_slot >= 0) {
        g_slots[s_my_slot].tid = 0;
        g_slots[s_my_slot].valid = 0;
        s_my_slot = -1;
    }
    InterlockedDecrement(&g_registered);
}

int xbox_EmuPaused(void)
{
    return g_paused != 0;
}

void xbox_EmuParkPoint(void)
{
    ThreadSlot *sl;
    int counted = 0;
    if (!g_paused)
        return;
    sl = s_my_slot >= 0 ? &g_slots[s_my_slot] : NULL;
    if (sl && InterlockedCompareExchange(&sl->state, 1, 0) == 0) {
        capture_regs(sl);
        InterlockedIncrement(&g_parked);
        counted = 1;
    }
    while (g_paused)
        Sleep(5);
    if (counted) {
        if (sl->restore_pending) {
            sl->restore_pending = 0;
            apply_regs(sl->restore_regs);
        }
        InterlockedExchange(&sl->state, 0);
        InterlockedDecrement(&g_parked);
    }
}

static int stable_want_ms(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("RECOMP_STATE_STABLE_MS");
        v = e ? atoi(e) : 2500;
        if (v < 100) v = 100;
    }
    return v;
}

/* Park every registered thread, bounded. Returns threads parked. */
static LONG emu_park_all(void)
{
    LONG want = g_registered;
    int waited_ms = 0;
    {
        uint32_t i;
        for (i = 0; i < MAX_THREAD_SLOTS; i++)
            g_slots[i].valid = 0;   /* valid = parked this episode */
    }
    InterlockedExchange(&g_paused, 1);
    {
        LONG last = -1;
        int stable_ms = 0;
        while (waited_ms < 5000) {
            Sleep(5);
            waited_ms += 5;
            if (g_parked >= want)
                break;
            /* Threads that only reach a park point when they next
             * block (or spin in guest code and never do) would hold
             * every snapshot for the full timeout. Stop once the
             * parked count has been stable for 150 ms. */
            if (g_parked == last) {
                stable_ms += 5;
                if (stable_ms >= stable_want_ms())
                    break;
            } else {
                last = g_parked;
                stable_ms = 0;
            }
        }
    }
#ifndef _WIN32
    if (g_parked < want) {
        /* Chase the threads that never reach a cooperative park
         * point (guest-code spinners) with SIGUSR1: their handler
         * captures registers and sleeps until release. */
        uint32_t i;
        for (i = 0; i < MAX_THREAD_SLOTS; i++)
            if (g_slots[i].tid && g_slots[i].role && !g_slots[i].valid)
                pthread_kill(g_slots[i].self, SIGUSR1);
        while (g_parked < want && waited_ms < 6000) {
            Sleep(5);
            waited_ms += 5;
        }
    }
#endif
    if (g_parked < want) {
        uint32_t i;
        fprintf(stderr, "  [STATE] snapshot with %ld/%ld threads parked "
                        "(%d ms); continuing best-effort\n",
                (long)g_parked, (long)want, waited_ms);
        if (getenv("RECOMP_STATE_DEBUG")) {
            for (i = 0; i < MAX_THREAD_SLOTS; i++)
                if (g_slots[i].tid)
                    fprintf(stderr, "  [STATE]   tid %u %-14s %s\n", g_slots[i].tid,
                            g_slots[i].role ? g_slots[i].role : "?",
                            g_slots[i].valid ? "parked(captured)" : "NOT parked");
        }
    }
    return g_parked;
}

static void emu_release_all(void)
{
    InterlockedExchange(&g_paused, 0);
#ifndef _WIN32
    {
        uint32_t i;
        for (i = 0; i < MAX_THREAD_SLOTS; i++)
            if (g_slots[i].sig_parked)
                pthread_kill(g_slots[i].self, SIGUSR2);
    }
#endif
}

static void *guest_ram(size_t *size_out)
{
    void *base = xbox_GetMemoryBase();
    size_t size = xbox_GetMappedSize();
    if (size_out)
        *size_out = size;
    return base;
}

/* File format: magic, u64 size, RAM bytes. */
static const char k_magic[8] = { 'H', 'R', 'S', 'S', '2', 0, 0, 0 };

const char *xbox_SaveStatePath(void)
{
    static char path[MAX_PATH];
    const char *dir = getenv("RECOMP_SAVESTATE_DIR");

    if (dir && *dir) {
        snprintf(path, sizeof path, "%s/state1.bin", dir);
        return path;
    }
    /* Fall back to the save dir the path layer resolved (its
     * s_save_dir is private; RECOMP_SAVE_DIR names the same root
     * the launcher sets). Default under $HOME/.local/share. */
    {
        const char *save = getenv("RECOMP_SAVE_DIR");
        const char *home = getenv("HOME");
        if (save && *save)
            snprintf(path, sizeof path, "%s/savestates/state1.bin", save);
        else if (home && *home)
            snprintf(path, sizeof path,
                     "%s/.local/share/xboxrecomp/savestates/state1.bin", home);
        else
            snprintf(path, sizeof path, "savestates/state1.bin");
    }
    return path;
}

static void ensure_parent_dir(const char *path)
{
    char tmp[MAX_PATH];
    char *slash;
    size_t len;
    char *p;

    snprintf(tmp, sizeof tmp, "%s", path);
    slash = strrchr(tmp, '/');
    if (!slash)
        slash = strrchr(tmp, '\\');
    if (!slash)
        return;
    *slash = 0;
    len = strlen(tmp);
    if (!len)
        return;
    for (p = tmp + 1; *p; p++) {
        if (*p == '/' || *p == '\\') {
            *p = 0;
#ifdef _WIN32
            _mkdir(tmp);
#else
            mkdir(tmp, 0755);
#endif
            *p = '/';
        }
    }
#ifdef _WIN32
    _mkdir(tmp);
#else
    mkdir(tmp, 0755);
#endif
    (void)len;
}

int xbox_SaveStateSave(const char *path)
{
    size_t size = 0;
    void *ram;
    FILE *f;
    uint64_t sz;
    char tmp[MAX_PATH];

    if (!path)
        path = xbox_SaveStatePath();
    ram = guest_ram(&size);
    if (!ram || !size) {
        fprintf(stderr, "  [STATE] no guest RAM to save\n");
        return -1;
    }
    ensure_parent_dir(path);
    if (emu_park_all() < g_registered) {
        fprintf(stderr, "  [STATE] save aborted: not all threads parked "
                        "(%ld/%ld); try again in a moment\n",
                (long)g_parked, (long)g_registered);
        emu_release_all();
        return -1;
    }
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    f = fopen(tmp, "wb");
    if (!f) {
        fprintf(stderr, "  [STATE] cannot create %s\n", tmp);
        emu_release_all();
        return -1;
    }
    sz = (uint64_t)size;
    fwrite(k_magic, 1, sizeof k_magic, f);
    fwrite(&sz, sizeof sz, 1, f);
    {
        uint32_t nvalid = 0, i;
        for (i = 0; i < MAX_THREAD_SLOTS; i++)
            if (g_slots[i].tid && g_slots[i].valid)
                nvalid++;
        fwrite(&nvalid, sizeof nvalid, 1, f);
        for (i = 0; i < MAX_THREAD_SLOTS; i++) {
            if (g_slots[i].tid && g_slots[i].valid) {
                fwrite(&g_slots[i].tid, sizeof(uint32_t), 1, f);
                fwrite(g_slots[i].regs, sizeof(uint32_t), 9, f);
            }
        }
        fprintf(stderr, "  [STATE] %u thread register sets captured\n", nvalid);
    }
    fwrite(ram, 1, size, f);
    if (fclose(f) != 0) {
        fprintf(stderr, "  [STATE] write failed for %s\n", tmp);
        remove(tmp);
        emu_release_all();
        return -1;
    }
    if (rename(tmp, path) != 0) {
        fprintf(stderr, "  [STATE] rename to %s failed\n", path);
        remove(tmp);
        emu_release_all();
        return -1;
    }
    emu_release_all();
    fprintf(stderr, "  [STATE] saved (%llu bytes) to %s\n",
            (unsigned long long)size, path);
    return 0;
}

/* Drop decoded textures: guest RAM changed wholesale under the GL
 * back end, so its cache entries (keyed by content hash of the old
 * RAM) must not survive. Weak link: present only in full builds. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak)) extern void xbox_Nv2aGlInvalidateTextures(void);
#endif

int xbox_SaveStateLoad(const char *path)
{
    size_t size = 0;
    void *ram;
    FILE *f;
    unsigned char magic[8];
    uint64_t sz = 0;

    if (!path)
        path = xbox_SaveStatePath();
    ram = guest_ram(&size);
    if (!ram || !size) {
        fprintf(stderr, "  [STATE] no guest RAM to load into\n");
        return -1;
    }
    f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "  [STATE] no saved state at %s\n", path);
        return -1;
    }
    if (fread(magic, 1, sizeof magic, f) != sizeof magic ||
        memcmp(magic, k_magic, sizeof k_magic) != 0 ||
        fread(&sz, sizeof sz, 1, f) != 1 || sz != (uint64_t)size) {
        fprintf(stderr, "  [STATE] %s is not a valid state for this "
                        "memory layout\n", path);
        fclose(f);
        return -1;
    }
    {
        struct { uint32_t tid; uint32_t regs[9]; } *saved = NULL;
        uint32_t nvalid = 0, i;
        if (fread(&nvalid, sizeof nvalid, 1, f) != 1 || nvalid > MAX_THREAD_SLOTS) {
            fprintf(stderr, "  [STATE] %s: bad slot count\n", path);
            fclose(f);
            return -1;
        }
        if (nvalid) {
            saved = (void *)calloc(nvalid, sizeof *saved);
            if (!saved || fread(saved, sizeof *saved, nvalid, f) != nvalid) {
                fprintf(stderr, "  [STATE] %s: short slot table\n", path);
                free(saved);
                fclose(f);
                return -1;
            }
        }
        if (emu_park_all() < g_registered) {
            fprintf(stderr, "  [STATE] load aborted: not all threads parked\n");
            free(saved);
            fclose(f);
            emu_release_all();
            return -1;
        }
        /* Every live thread needs a saved register set: a thread
         * created after the snapshot has no consistent past to
         * resume into. Refuse rather than corrupt the run. */
        {
            uint32_t j;
            int missing = 0;
            for (j = 0; j < MAX_THREAD_SLOTS; j++) {
                uint32_t i;
                if (!g_slots[j].tid)
                    continue;
                for (i = 0; i < nvalid; i++)
                    if (saved[i].tid == g_slots[j].tid)
                        break;
                if (i == nvalid)
                    missing = 1;
            }
            if (missing) {
                fprintf(stderr, "  [STATE] load aborted: live threads "
                                "younger than the snapshot\n");
                free(saved);
                fclose(f);
                emu_release_all();
                return -1;
            }
        }
        /* Stage register restores before unparking; each thread
         * applies its own as it leaves the park point. */
        for (i = 0; i < nvalid; i++) {
            uint32_t j;
            for (j = 0; j < MAX_THREAD_SLOTS; j++) {
                if (g_slots[j].tid == saved[i].tid) {
                    memcpy(g_slots[j].restore_regs, saved[i].regs,
                           sizeof saved[i].regs);
                    g_slots[j].restore_pending = 1;
                    break;
                }
            }
        }
        free(saved);
    }
    if (fread(ram, 1, size, f) != size) {
        fprintf(stderr, "  [STATE] short read from %s (state NOT loaded)\n", path);
        fclose(f);
        emu_release_all();
        return -1;
    }
    fclose(f);
    emu_release_all();
#if defined(__GNUC__) || defined(__clang__)
    if (xbox_Nv2aGlInvalidateTextures)
        xbox_Nv2aGlInvalidateTextures();
#endif
    fprintf(stderr, "  [STATE] loaded (%llu bytes) from %s\n",
            (unsigned long long)size, path);
    return 0;
}

/* ---- rewind ring -------------------------------------------------------- */

static uint8_t **g_ring;
static struct { uint32_t tid; uint32_t regs[9]; } *g_ring_slots;
static uint32_t *g_ring_nslots;
static int g_ring_depth;
static int g_ring_next;
static unsigned long long g_ring_last_ms;

static int g_rewind_force = -1;

void xbox_RewindSetEnabled(int on)
{
    g_rewind_force = on ? 1 : 0;
}

int xbox_RewindEnabled(void)
{
    static int on = -1;
    if (g_rewind_force >= 0)
        return g_rewind_force;
    if (on < 0) {
        const char *e = getenv("RECOMP_REWIND");
        on = (e && *e && strcmp(e, "0") != 0) ? 1 : 0;
    }
    return on;
}

static int rewind_depth(void)
{
    const char *e = getenv("RECOMP_REWIND_DEPTH");
    int d = e ? atoi(e) : 12;
    if (d < 2) d = 2;
    if (d > 64) d = 64;
    return d;
}

static int rewind_interval_ms(void)
{
    const char *e = getenv("RECOMP_REWIND_MS");
    int ms = e ? atoi(e) : 500;
    return ms < 50 ? 50 : ms;
}

static unsigned long long now_ms(void)
{
    return (unsigned long long)GetTickCount64();
}

void xbox_RewindTick(void)
{
    size_t size = 0;
    void *ram;
    unsigned long long t;
    int i;

    if (!xbox_RewindEnabled())
        return;
    t = now_ms();
    if (g_ring && t - g_ring_last_ms < (unsigned long long)rewind_interval_ms())
        return;
    ram = guest_ram(&size);
    if (!ram || !size)
        return;
    if (!g_ring) {
        size_t bytes = size;
        g_ring_depth = rewind_depth();
        g_ring = (uint8_t **)calloc((size_t)g_ring_depth, sizeof *g_ring);
        g_ring_slots = (void *)calloc((size_t)g_ring_depth,
                                      sizeof *g_ring_slots * MAX_THREAD_SLOTS);
        g_ring_nslots = (uint32_t *)calloc((size_t)g_ring_depth, sizeof *g_ring_nslots);
        if (!g_ring || !g_ring_slots || !g_ring_nslots)
            return;
        for (i = 0; i < g_ring_depth; i++) {
            g_ring[i] = (uint8_t *)malloc(bytes);
            if (!g_ring[i])
                return;
        }
        g_ring_next = 0;
    }
    if (emu_park_all() < g_registered) {
        emu_release_all();
        g_ring_last_ms = t;
        return;
    }
    memcpy(g_ring[g_ring_next], ram, size);
    {
        uint32_t n = 0, j;
        for (j = 0; j < MAX_THREAD_SLOTS; j++) {
            if (g_slots[j].tid && g_slots[j].valid) {
                g_ring_slots[g_ring_next * MAX_THREAD_SLOTS + n].tid =
                    g_slots[j].tid;
                memcpy(g_ring_slots[g_ring_next * MAX_THREAD_SLOTS + n].regs,
                       g_slots[j].regs, sizeof g_slots[j].regs);
                n++;
            }
        }
        g_ring_nslots[g_ring_next] = n;
    }
    emu_release_all();
    g_ring_next = (g_ring_next + 1) % g_ring_depth;
    g_ring_last_ms = t;
}

int xbox_RewindStepBack(void)
{
    size_t size = 0;
    void *ram;
    int idx;

    if (!xbox_RewindEnabled() || !g_ring)
        return 0;
    ram = guest_ram(&size);
    if (!ram || !size)
        return 0;
    /* Newest capture is at next-1; stepping back restores it and
     * moves the write cursor there, so repeated presses walk back
     * and a fresh capture overwrites the abandoned future. */
    idx = (g_ring_next - 1 + g_ring_depth) % g_ring_depth;
    if (idx == g_ring_next)
        return 0;
    if (emu_park_all() < g_registered) {
        emu_release_all();
        return 0;
    }
    memcpy(ram, g_ring[idx], size);
    {
        uint32_t i, j;
        for (i = 0; i < g_ring_nslots[idx]; i++) {
            uint32_t tid = g_ring_slots[idx * MAX_THREAD_SLOTS + i].tid;
            for (j = 0; j < MAX_THREAD_SLOTS; j++) {
                if (g_slots[j].tid == tid) {
                    memcpy(g_slots[j].restore_regs,
                           g_ring_slots[idx * MAX_THREAD_SLOTS + i].regs,
                           sizeof g_slots[j].restore_regs);
                    g_slots[j].restore_pending = 1;
                    break;
                }
            }
        }
    }
    emu_release_all();
#if defined(__GNUC__) || defined(__clang__)
    if (xbox_Nv2aGlInvalidateTextures)
        xbox_Nv2aGlInvalidateTextures();
#endif
    g_ring_next = idx;
    g_ring_last_ms = now_ms();
    fprintf(stderr, "  [STATE] rewound to ring slot %d\n", idx);
    return 1;
}
