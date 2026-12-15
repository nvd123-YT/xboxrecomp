/**
 * A real GPU render back end for the pushbuffer executor.
 *
 * The executor decodes the title's NV2A pushbuffer and, without a back end,
 * rasterises every triangle on the CPU into guest memory. That is correct but
 * costs tens of milliseconds a frame at 640x480, so a 60 Hz title runs at one
 * or two. This back end hands the decoded work to OpenGL instead: the same
 * surface, clears, triangles, textures and blend/depth state the CPU path
 * consumes, drawn by the host GPU into an off-screen framebuffer, then read
 * back once per flip for the window (and, when the title needs it, guest
 * memory).
 *
 * macOS is the first host: CGL gives us a core-profile context on any thread,
 * which matters because the executor runs on the NV2A poll thread rather than
 * the AppKit main thread. The rendering itself is plain OpenGL 3.2 core, so
 * the same source can grow EGL/WGL context creation for the other hosts.
 *
 * Registered by the title's boot sequence (xboxrecomp's POSIX entry point does
 * this for this project); it is inert until then. RECOMP_GL_DISABLE=1 keeps
 * the CPU rasteriser for A/B comparison.
 */
#if defined(__APPLE__) && !defined(RECOMP_NO_GL_BACKEND)

#include <OpenGL/OpenGL.h>
#include <OpenGL/gl3.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nv2a_backend.h"

/* The window half lives in src/video/fb_present_sdl.c. A back end presents
 * complete RGBA frames itself rather than leaving the window to guess at the
 * guest surface's pitch and format -- the title renders 1280x480 here, and
 * the window's 640x480 assumptions refused it. */
extern void xbox_FramebufferWindowPresentRGBA(const uint8_t *rgba,
                                              uint32_t w, uint32_t h,
                                              uint32_t logical_w,
                                              uint32_t logical_h);
extern void xbox_FramebufferWindowSetRGBAOwner(int on);
extern void xbox_FramebufferWindowPauseGate(void);

/* ── Context and objects ─────────────────────────────────────────────── */

static CGLContextObj s_ctx;
static int   s_ready;
static int   s_failed;

static GLuint s_prog, s_vao, s_vbo;
static GLuint s_fbo, s_fbo_tex, s_fbo_depth;
static uint32_t s_fbo_w, s_fbo_h;

/* Render targets are per colour surface, keyed by guest VA. A title that
 * renders to an offscreen surface and then blits it to the display surface
 * by sampling it as a texture (Hit & Run does; so do shadow and reflection
 * passes everywhere) needs the offscreen content to survive the blit draw,
 * whose own target has a different size. One shared FBO recreated on size
 * change destroyed the scene before the blit sampled it -- and the blit
 * then decoded black guest RAM -- leaving a black frame with only the
 * direct-to-display HUD visible. The s_fbo* globals mirror the slot most
 * recently bound, which is what flip presents. */
typedef struct { uint32_t va, w, h, gw, gh, used, touched; GLuint fbo, tex, depth; } GlSurf;
    /* used: last render-bind clock (cross-size blit direction);
     * touched: last any use (render or sample) for eviction. */
#define GL_SURF_MAX 16
static GlSurf s_surfs[GL_SURF_MAX];
static int    s_surf_count;
static uint32_t s_surf_clock;
static uint32_t s_cur_surf_va;
static GlSurf *s_cur_surf;

/* RECOMP_RENDER_SCALE=<float>: internal render resolution multiplier for
 * graphical upscale (1 = guest native, 6 = 7680-wide from a 1280 surface).
 * FBOs are allocated at guest*scale; the vertex shader still maps guest
 * pixels through uSize, so NDC is unchanged and sampling a surface by its
 * guest dims still matches (surf_find keys on gw/gh). */
static float render_scale(void)
{
    static float v = -1.0f;
    if (v < 0) {
        const char *e = getenv("RECOMP_RENDER_SCALE");
        v = e ? strtof(e, NULL) : 1.0f;
        if (v < 0.25f) v = 0.25f;
        if (v > 16.0f) v = 16.0f;
    }
    return v;
}
/* Scratch target for copying a surface texture that a draw samples while
 * rendering into it (GL feedback loop). */
static GLuint s_copy_fbo, s_copy_tex;
static uint32_t s_copy_w, s_copy_h;

static GLint s_u_size, s_u_z, s_u_tex, s_u_tex_size, s_u_use_tex,
             s_u_alpha_test, s_u_alpha_ref, s_u_force_white, s_u_force_uv, s_u_affine_uv,
             s_u_aniso, s_u_lod_override, s_u_rhw_vis, s_u_quad_diff, s_u_hybrid,
             s_u_aa, s_u_round;

static uint8_t *s_readback;
static size_t   s_readback_cap;
static uint32_t s_frame_w, s_frame_h;
static uint32_t s_frame_lw, s_frame_lh;   /* logical (title) size */
static unsigned s_flip_no;
static int s_seen_resume_title;    /* 80B37000 drawn this flip */
static int s_was_resume_title;     /* ...and last flip (screen tag) */
static int      s_trace_frame = -2;
static int      s_trace_from = -1;
static int      s_trace_new_after = -1;
static unsigned s_trace_frames;
static unsigned s_trace_draws;
static unsigned s_draw_seq;    /* draws since last flip, all draws (clear logs) */
static int s_cyan_this_flip;   /* a FF80FFFF clear ran this flip (watch gate) */

static uint32_t s_clear_depth_raw;      /* for glClearDepth on the next clear */
static uint32_t s_last_aa_x = 1, s_last_aa_y = 1;
static float    s_depth_min = 0.0f, s_depth_max = 1.0f;

#ifndef GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT
#define GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT 0x84FE
#endif
#ifndef GL_TEXTURE_MAX_ANISOTROPY_EXT
#define GL_TEXTURE_MAX_ANISOTROPY_EXT 0x84FE
#endif

static const char *VS =
"#version 150 core\n"
"in vec4 aPos;\n"
"in vec4 aColor;\n"
"in vec2 aUV;\n"
"in float aRhw;\n"
"uniform vec2 uSize;\n"
"uniform vec2 uZ;\n"          /* scale, offset: d = aPos.z * scale + offset */
"uniform vec2 uAa;\n"         /* surface AA factor (logical -> real pixels) */
"uniform float uRound;\n"     /* 1: snap like Xemu roundScreenCoords */
"out vec4 vColor;\n"
"out vec2 vUV;\n"
"out vec2 vUVw;\n"
"out float vRhw;\n"
"void main() {\n"
"    vec2 sp = aPos.xy;\n"
"    if (uRound != 0.0) {\n"
"        vec2 lp = sp / uAa;\n"
"        sp = trunc(lp * 16.0) / 16.0 * uAa;\n"
"    }\n"
"    vec2 ndc = vec2(sp.x / uSize.x * 2.0 - 1.0,\n"
"                    1.0 - sp.y / uSize.y * 2.0);\n"
"    float d = clamp(aPos.z * uZ.x + uZ.y, 0.0, 1.0);\n"
"    gl_Position = vec4(ndc, d * 2.0 - 1.0, 1.0);\n"
"    vColor = aColor.bgra;\n"   /* 0xAARRGGBB in memory is B,G,R,A bytes */
"    vUV = aUV;\n"
"    vUVw = aUV * aPos.w;\n"
"    vRhw = aPos.w;\n"
"}\n";

static const char *FS =
"#version 150 core\n"
"in vec4 vColor;\n"
"in vec2 vUV;\n"
"in vec2 vUVw;\n"
"in float vRhw;\n"
"uniform sampler2D uTex;\n"
"uniform vec2 uTexSize;\n"
"uniform int uUseTex;\n"
"uniform int uAlphaTest;\n"
"uniform float uAlphaRef;\n"
"uniform float uForceWhite;\n"
"uniform float uForceUV;\n"
"uniform float uAffineUV;\n"
"uniform float uRhwVis;\n"
"uniform float uQuadDiff;\n"
"uniform float uHybrid;\n"
"uniform float uAniso;\n"   /* software aniso taps (macOS GL has no EXT aniso) */
"uniform float uLodOverride;\n"  /* >=0: force textureLod (diagnostic) */
"out vec4 oColor;\n"
"vec4 sample_tex(vec2 uvT, vec2 duvdxT, vec2 duvdyT) {\n"
"    vec2 uv = uvT / uTexSize;\n"
"    if (uLodOverride >= 0.0) return textureLod(uTex, uv, uLodOverride);\n"
"    if (uAniso > 1.5 && uForceUV == 0.0) {\n"
"        vec2 dx = duvdxT;\n"
"        vec2 dy = duvdyT;\n"
"        float lx = length(dx), ly = length(dy);\n"
"        /* Mip by the MINOR axis (hardware aniso): taps spread along\n"
"         * the major axis at this lod. Major-axis lod swims. */\n"
"        float lod = log2(max(min(lx, ly), 1e-5));\n"
"        float ratio = clamp(max(lx, ly) / max(min(lx, ly), 1e-5), 1.0, uAniso);\n"
"        float steps = ceil(ratio);\n"
"        /* Taps must spread across the WHOLE major-axis footprint\n"
"         * (major = texels traversed per pixel), spaced major/steps\n"
"         * apart. A unit-texel step clusters them at the centre and\n"
"         * grazing ground aliases anyway. */\n"
"        vec2 major = lx > ly ? dx : dy;\n"
"        vec2 dir = major / (steps * uTexSize);\n"
"        vec4 acc = vec4(0.0);\n"
"        for (int i = 0; i < 8; i++) {\n"
"            if (float(i) >= steps) break;\n"
"            acc += textureLod(uTex, uv + dir * (float(i) - (steps - 1.0) * 0.5), lod);\n"
"        }\n"
"        return acc / steps;\n"
"    }\n"
"    return textureGrad(uTex, uv, duvdxT / uTexSize, duvdyT / uTexSize);\n"
"}\n"
"void main() {\n"
"    vec4 t = vec4(1.0);\n"
"    if (uUseTex != 0) {\n"
"        vec2 uvT;\n"
"        vec2 duvdxT;\n"
"        vec2 duvdyT;\n"
"        /* Perspective-correct UV derivatives, computed analytically\n"
"         * from the (screen-linear) varying derivatives: d(uv) =\n"
"         * (d(uvw)*rhw - uvw*d(rhw)) / rhw^2. Quad finite differences\n"
"         * of the already-divided uv misestimate the footprint at\n"
"         * grazing angles, and the mip level swims as the camera\n"
"         * moves (worst at the bottom of the screen). */\n"
"        if (uForceUV != 0.0) {\n"
"            uvT = vec2(0.5) * uTexSize;\n"
"            duvdxT = vec2(0.0);\n"
"            duvdyT = vec2(0.0);\n"
"        } else if (uAffineUV != 0.0 || vRhw == 0.0) {\n"
"            uvT = vUV;\n"
"            duvdxT = dFdx(vUV);\n"
"            duvdyT = dFdy(vUV);\n"
"        } else {\n"
"            float ir2 = 1.0 / max(vRhw * vRhw, 1e-12);\n"
"            uvT = vUVw / vRhw;\n"
"            duvdxT = (dFdx(vUVw) * vRhw - vUVw * dFdx(vRhw)) * ir2;\n"
"            duvdyT = (dFdy(vUVw) * vRhw - vUVw * dFdy(vRhw)) * ir2;\n"
"            if (uQuadDiff != 0.0) {\n"
"                duvdxT = dFdx(uvT);\n"
"                duvdyT = dFdy(uvT);\n"
"            }\n"
"        }\n"
"        t = sample_tex(uvT, duvdxT, duvdyT);\n"
"    }\n"
"    vec4 c = vColor * t;\n"
"    if (uRhwVis != 0.0) {\n"
"        float dq = abs((vUVw.x / max(vRhw, 1e-6)) - vUV.x);\n"
"        c = vec4(clamp(dq * 0.02, 0.0, 1.0), clamp(vRhw * 16.0, 0.0, 1.0), 0.0, 1.0);\n"
"    }\n"
"    if (uRhwVis != 0.0 && !(vRhw >= 0.0)) c = vec4(1.0, 0.0, 1.0, 1.0);\n"
    "    if (uForceWhite != 0.0) c = t;\n"
"    if (uAlphaTest != 0 && c.a < uAlphaRef)\n"
"        discard;\n"
"    oColor = c;\n"
"}\n";

static GLuint compile_shader(GLenum type, const char *src)
{
    GLuint sh = glCreateShader(type);
    GLint ok = 0;
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        GLsizei n = 0;
        glGetShaderInfoLog(sh, sizeof log, &n, log);
        fprintf(stderr, "  [GL] shader compile failed: %.*s\n", (int)n, log);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static int init_context(void)
{
    CGLPixelFormatAttribute attribs[] = {
        kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_3_2_Core,
        kCGLPFAColorSize,     (CGLPixelFormatAttribute)24,
        kCGLPFAAlphaSize,     (CGLPixelFormatAttribute)8,
        kCGLPFADepthSize,     (CGLPixelFormatAttribute)24,
        kCGLPFAStencilSize,   (CGLPixelFormatAttribute)8,
        kCGLPFAAccelerated,
        kCGLPFAClosestPolicy,
        (CGLPixelFormatAttribute)0
    };
    CGLPixelFormatObj pf = NULL;
    GLint npix = 0;
    GLuint vs, fs;
    CGLError e;

    if (s_ready)
        return 1;
    if (s_failed)
        return 0;

    e = CGLChoosePixelFormat(attribs, &pf, &npix);
    if (e != kCGLNoError || !pf) {
        fprintf(stderr, "  [GL] no core-profile pixel format (%d)\n", (int)e);
        s_failed = 1;
        return 0;
    }
    e = CGLCreateContext(pf, NULL, &s_ctx);
    CGLDestroyPixelFormat(pf);
    if (e != kCGLNoError || !s_ctx) {
        fprintf(stderr, "  [GL] context creation failed (%d)\n", (int)e);
        s_failed = 1;
        return 0;
    }
    CGLSetCurrentContext(s_ctx);

    vs = compile_shader(GL_VERTEX_SHADER, VS);
    fs = compile_shader(GL_FRAGMENT_SHADER, FS);
    if (!vs || !fs) {
        s_failed = 1;
        return 0;
    }
    s_prog = glCreateProgram();
    glAttachShader(s_prog, vs);
    glAttachShader(s_prog, fs);
    glBindAttribLocation(s_prog, 0, "aPos");
    glBindAttribLocation(s_prog, 1, "aColor");
    glBindAttribLocation(s_prog, 2, "aUV");
    glBindAttribLocation(s_prog, 3, "aRhw");
    glLinkProgram(s_prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    {
        GLint ok = 0;
        glGetProgramiv(s_prog, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[2048];
            GLsizei n = 0;
            glGetProgramInfoLog(s_prog, sizeof log, &n, log);
            fprintf(stderr, "  [GL] program link failed: %.*s\n", (int)n, log);
            s_failed = 1;
            return 0;
        }
    }
    s_u_size       = glGetUniformLocation(s_prog, "uSize");
    s_u_z          = glGetUniformLocation(s_prog, "uZ");
    s_u_aa         = glGetUniformLocation(s_prog, "uAa");
    s_u_round      = glGetUniformLocation(s_prog, "uRound");
    s_u_tex        = glGetUniformLocation(s_prog, "uTex");
    s_u_tex_size   = glGetUniformLocation(s_prog, "uTexSize");
    s_u_use_tex    = glGetUniformLocation(s_prog, "uUseTex");
    s_u_alpha_test = glGetUniformLocation(s_prog, "uAlphaTest");
    s_u_force_white = glGetUniformLocation(s_prog, "uForceWhite");
    s_u_force_uv = glGetUniformLocation(s_prog, "uForceUV");
    s_u_affine_uv = glGetUniformLocation(s_prog, "uAffineUV");
    s_u_rhw_vis   = glGetUniformLocation(s_prog, "uRhwVis");
    s_u_quad_diff = glGetUniformLocation(s_prog, "uQuadDiff");
    s_u_hybrid    = glGetUniformLocation(s_prog, "uHybrid");
    s_u_aniso     = glGetUniformLocation(s_prog, "uAniso");
    s_u_lod_override = glGetUniformLocation(s_prog, "uLodOverride");
    s_u_alpha_ref  = glGetUniformLocation(s_prog, "uAlphaRef");

    glGenVertexArrays(1, &s_vao);
    glGenBuffers(1, &s_vbo);
    glBindVertexArray(s_vao);
    glBindBuffer(GL_ARRAY_BUFFER, s_vbo);
    {
        /* Bind by the LINKED locations, not the requested ones: if the
         * linker placed an attribute elsewhere (observed with aRhw on
         * Apple GL), the VAO feeds the wrong slot and the attribute
         * reads its generic constant (aRhw = 1.0: perspective-correct
         * UVs silently degrade to affine -- ground textures swim). */
        static const struct { const char *name; GLint size; GLenum type;
                              size_t off; } attrs[4] = {
            { "aPos",   4, GL_FLOAT,         offsetof(Nv2aVertex, x) },
            { "aColor", 4, GL_UNSIGNED_BYTE, offsetof(Nv2aVertex, diffuse) },
            { "aUV",    2, GL_FLOAT,         offsetof(Nv2aVertex, u) },
            { "aRhw",   1, GL_FLOAT,         offsetof(Nv2aVertex, rhw) },
        };
        int ai;
        for (ai = 0; ai < 4; ai++) {
            GLint loc = glGetAttribLocation(s_prog, attrs[ai].name);
            fprintf(stderr, "  [GL] attrib %s -> %d\n", attrs[ai].name, (int)loc);
            if (loc < 0)
                continue;
            glEnableVertexAttribArray((GLuint)loc);
            glVertexAttribPointer((GLuint)loc, attrs[ai].size, attrs[ai].type,
                                  attrs[ai].type != GL_FLOAT, sizeof(Nv2aVertex),
                                  (const void *)attrs[ai].off);
        }
    }
    glBindVertexArray(0);

    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DITHER);

    fprintf(stderr, "  [GL] %s on %s\n",
            (const char *)glGetString(GL_VERSION),
            (const char *)glGetString(GL_RENDERER));
    s_ready = 1;
    return 1;
}

static void surf_delete(GlSurf *sf)
{
    if (sf->fbo)   glDeleteFramebuffers(1, &sf->fbo);
    if (sf->tex)   glDeleteTextures(1, &sf->tex);
    if (sf->depth) glDeleteRenderbuffers(1, &sf->depth);
    sf->fbo = sf->tex = sf->depth = 0;
}

static void dump_fbo_file(GLuint fbo, uint32_t w, uint32_t h, const char *path);

/* Bind (creating if needed) the render target for colour surface `va` at
 * w x h, and mirror it into the s_fbo* globals. */
static int ensure_fbo(uint32_t va, uint32_t w, uint32_t h)
{
    GlSurf *sf = NULL;
    int i;

    if (!w || !h)
        return 0;
    /* Keyed by VA *and* size: a title renders into the same surface memory
     * at a smaller clip (Hit & Run's 238x120 minimap pass mid-frame, on the
     * 1280x480 frame surface's VA). Keying by VA alone recreated that
     * surface's FBO at the small size here, destroying the scene drawn so
     * far; the frame then came back at full size blank -- black gameplay
     * with only the later HUD visible. Cutscenes, which skip the minimap
     * pass, rendered fine. */
    for (i = 0; i < s_surf_count; i++)
        if (s_surfs[i].va == va && s_surfs[i].gw == w && s_surfs[i].gh == h) { sf = &s_surfs[i]; break; }
    if (sf && sf->fbo) {
        /* Cross-size switch at the same VA between LARGE surfaces
         * (the front-end's 1278x479 scene pass and 1280x480 panel
         * pass sharing one guest memory): copy the sibling's pixels
         * over so the scene shows through the panel's transparent
         * interior. Gated to large surfaces only -- blitting the
         * 640/238 passes mid-transition smeared fades (reverted
         * attempts). RECOMP_GL_NO_BLITSYNC=1 disables. */
        static int no_sync = -1;
        GlSurf *old = NULL;
        if (no_sync < 0)
            no_sync = getenv("RECOMP_GL_NO_BLITSYNC") ? 1 : 0;
        for (i = 0; i < s_surf_count; i++) {
            if (s_surfs[i].va == va && &s_surfs[i] != sf && s_surfs[i].fbo
                && (!old || s_surfs[i].used > old->used))
                old = &s_surfs[i];
        }
        {
            static const char *swl = (const char *)-1;
            if (swl == (const char *)-1)
                swl = getenv("RECOMP_GL_SWITCH_LOG");
            if (swl && s_cur_surf_va == va && s_cur_surf != sf)
                fprintf(stderr, "  [SWITCH] flip=%u drawseq=%u va=%08X %ux%u -> %ux%u blit=%d\n",
                        s_flip_no, s_draw_seq, va,
                        s_cur_surf ? s_cur_surf->gw : 0,
                        s_cur_surf ? s_cur_surf->gh : 0,
                        sf->gw, sf->gh,
                        (!no_sync && old && old->used > sf->used
                         && sf->gw >= 1000 && old->gw >= 1000) ? 1 : 0);
        }
        if (!no_sync && old && old->used > sf->used
            && sf->gw >= 1000 && old->gw >= 1000) {
            GLsizei bw = (GLsizei)(old->w < sf->w ? old->w : sf->w);
            GLsizei bh = (GLsizei)(old->h < sf->h ? old->h : sf->h);
            if (getenv("RECOMP_GL_BLIT_LOG"))
                fprintf(stderr, "  [BLIT] flip=%u va=%08X %ux%u -> %ux%u\n",
                        s_flip_no, va, old->gw, old->gh, sf->gw, sf->gh);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, old->fbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, sf->fbo);
            glBlitFramebuffer(0, 0, bw, bh, 0, 0, bw, bh,
                              GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, sf->fbo);
        }
        sf->used = sf->touched = ++s_surf_clock;
        s_fbo = sf->fbo; s_fbo_tex = sf->tex; s_fbo_depth = sf->depth;
        s_fbo_w = sf->w; s_fbo_h = sf->h; s_cur_surf_va = va; s_cur_surf = sf;
        return 1;
    }
    if (!sf) {
        if (s_surf_count < GL_SURF_MAX) {
            sf = &s_surfs[s_surf_count++];
        } else {
            sf = &s_surfs[0];
            for (i = 1; i < GL_SURF_MAX; i++)
                if (s_surfs[i].touched < sf->touched) sf = &s_surfs[i];
        }
        memset(sf, 0, sizeof *sf);
        sf->va = va;
    }
    surf_delete(sf);
    {
        /* Allocated (render) size: guest dims * RECOMP_RENDER_SCALE,
         * clamped so a stray env cannot ask for a gigantic target. */
        float sc = render_scale();
        uint32_t fw = (uint32_t)(w * sc + 0.5f), fh = (uint32_t)(h * sc + 0.5f);
        if (fw < 1) fw = 1;
        if (fh < 1) fh = 1;
        if (fw > 8192) fw = 8192;
        if (fh > 8192) fh = 8192;
        sf->gw = w; sf->gh = h; sf->w = fw; sf->h = fh;
        w = fw; h = fh;
    }
    sf->used = sf->touched = ++s_surf_clock;
    glGenTextures(1, &sf->tex);
    glBindTexture(GL_TEXTURE_2D, sf->tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)w, (GLsizei)h, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glGenRenderbuffers(1, &sf->depth);
    glBindRenderbuffer(GL_RENDERBUFFER, sf->depth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8,
                          (GLsizei)w, (GLsizei)h);
    glGenFramebuffers(1, &sf->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, sf->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, sf->tex, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                              GL_RENDERBUFFER, sf->depth);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        fprintf(stderr, "  [GL] framebuffer incomplete\n");
        s_failed = 1;
        return 0;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    s_fbo = sf->fbo; s_fbo_tex = sf->tex; s_fbo_depth = sf->depth;
    s_fbo_w = w; s_fbo_h = h; s_cur_surf_va = va; s_cur_surf = sf;
    s_clear_depth_raw = 0;
    return 1;
}

/* The cached render target for guest VA `va` at w x h, or NULL. */
static GlSurf *surf_find(uint32_t va, uint32_t w, uint32_t h)
{
    int i;
    for (i = 0; i < s_surf_count; i++)
        if (s_surfs[i].va == va && s_surfs[i].gw == w && s_surfs[i].gh == h
            && s_surfs[i].tex) {
            s_surfs[i].touched = ++s_surf_clock;   /* eviction clock only */
            return &s_surfs[i];
        }
    return NULL;
}

/* ── Texture cache ───────────────────────────────────────────────────── */

typedef struct {
    uint32_t offset, color, width, height, pitch, levels, filter, palette;
    GLuint   id;
    uint32_t used;              /* frame counter for eviction */
    uint64_t hash;              /* guest-bytes fingerprint at upload time */
} GlTex;

#define GL_TEX_MAX 256
static GlTex  s_textures[GL_TEX_MAX];
static int    s_texture_count;
static uint32_t s_frame;

/* Decoded texture bytes, reused across uploads (0xAARRGGBB -> RGBA8). */
static uint8_t *s_tex_scratch;
static size_t   s_tex_scratch_cap;

/* Guest RAM changed wholesale (save-state load / rewind): every cached
 * texture's content hash is stale. Drop the cache (ids deleted);
 * surface FBOs keep their contents and reconverge next frame. */
static volatile int s_invalidate_pending;

void xbox_Nv2aGlInvalidateTextures(void)
{
    /* Callable from any thread (the presenter on save-state load):
     * only flags it. The deletion itself runs on the GL thread at
     * the next draw/clear, where the context is current -- calling
     * glDeleteTextures from the presenter thread crashed (no GL
     * context there). */
    s_invalidate_pending = 1;
}

static void gl_invalidate_run(void)
{
    int i;
    if (!s_invalidate_pending || !s_ready)
        return;
    s_invalidate_pending = 0;
    for (i = 0; i < s_texture_count; i++)
        if (s_textures[i].id)
            glDeleteTextures(1, &s_textures[i].id);
    memset(s_textures, 0, sizeof s_textures);
    s_texture_count = 0;
}

/* Texture parameters the way Xemu applies them on every bind
 * (hw/xbox/nv2a/pgraph/gl/texture.c apply_texture_parameters and
 * gl/constants.h): SET_TEXTURE_FILTER carries small field indices,
 * not GL enums -- MIN bits 16-21, MAG bits 24-27, LOD_BIAS bits
 * 0-12 (signed, /256). An earlier version here compared the
 * extracted byte against GL enum values (0x2700..), which can never
 * match an 8-bit field, so no texture ever received mipmaps or
 * linear filtering: everything sampled NEAREST level 0 and
 * minified textures crawled/shimmered as the camera moved.
 * RECOMP_GL_NO_MIPMAP=1 strips mipmapped min filters (A/B test). */
static GLint gl_min_filter(uint32_t filter, int strip_mips)
{
    static int no_mip = -1;
    if (no_mip < 0)
        no_mip = getenv("RECOMP_GL_NO_MIPMAP") ? 1 : 0;
    if (no_mip)
        strip_mips = 1;
    switch ((filter >> 16) & 0x3F) {
    case 1:  return GL_NEAREST;                        /* BOX_LOD0 */
    case 2:  return GL_LINEAR;                         /* TENT_LOD0 */
    case 3:  return strip_mips ? GL_NEAREST : GL_NEAREST_MIPMAP_NEAREST;
    case 4:  return strip_mips ? GL_LINEAR  : GL_LINEAR_MIPMAP_NEAREST;
    case 5:  return strip_mips ? GL_NEAREST : GL_NEAREST_MIPMAP_LINEAR;
    case 6:  return strip_mips ? GL_LINEAR  : GL_LINEAR_MIPMAP_LINEAR;
    case 7:  return GL_LINEAR;                         /* CONVOLUTION_2D_LOD0 */
    default: return GL_NEAREST;
    }
}

static GLint gl_mag_filter(uint32_t filter)
{
    /* 1 = point, 2 = tent (linear), 4 = convolution (linear approx, Xemu) */
    return ((filter >> 24) & 0xF) == 1 ? GL_NEAREST : GL_LINEAR;
}

static GLint gl_wrap_mode(uint32_t addr)
{
    switch (addr) {
    case 1:  return GL_REPEAT;
    case 2:  return GL_MIRRORED_REPEAT;
    case 4:  return GL_CLAMP_TO_BORDER;
    default: return GL_CLAMP_TO_EDGE;   /* 3 clamp; 5 clamp approximated (Xemu) */
    }
}

static int gl_min_is_mipmapped(uint32_t filter)
{
    uint32_t m = (filter >> 16) & 0x3F;
    return m >= 3 && m <= 6;
}

/* Apply wrap/filter/lod-bias/anisotropy (+ LOD clamps on decoded
 * textures). `surface` textures are render targets sampled back:
 * they carry a single level, so mipmapped min filters degrade to
 * their LOD0 forms, as Xemu's BASE/MAX_LEVEL=0 surface handling. */
static void apply_tex_params(const Nv2aTexture *t, int surface)
{
    GLint wu = gl_wrap_mode(t->addr_u), wv = gl_wrap_mode(t->addr_v);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wu);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wv);
    if (wu == GL_CLAMP_TO_BORDER || wv == GL_CLAMP_TO_BORDER) {
        float bc[4] = { ((t->border >> 16) & 0xFF) / 255.0f,
                        ((t->border >> 8) & 0xFF) / 255.0f,
                        (t->border & 0xFF) / 255.0f,
                        ((t->border >> 24) & 0xFF) / 255.0f };
        glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, bc);
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER,
                    gl_min_filter(t->filter, surface));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER,
                    gl_mag_filter(t->filter));
    if (surface)
        return;
    {
        int bias = (int)(t->filter & 0x1FFF);
        if (bias & 0x1000)
            bias -= 0x2000;
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, bias / 256.0f);
    }
    {
        static float max_aniso = -1.0f;
        static float force_aniso = -1.0f;
        float want = t->aniso ? (float)t->aniso : 1.0f;
        if (max_aniso < 0) {
            glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &max_aniso);
            if (max_aniso < 1.0f)
                max_aniso = 1.0f;
            fprintf(stderr, "  [GL] max anisotropy %g\n", (double)max_aniso);
        }
        if (force_aniso < 0) {
            const char *e = getenv("RECOMP_GL_ANISO");
            force_aniso = e ? (float)atof(e) : 0.0f;
        }
        if (force_aniso > 0.0f)
            want = force_aniso;
        if (want > max_aniso)
            want = max_aniso;
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, want);
    }
    if (gl_min_is_mipmapped(t->filter)) {
        /* LOD clamps (TEXCTL0 MIN/MAX_LOD_CLAMP) over the generated
         * chain, as Xemu's BASE_LEVEL/MAX_LEVEL. max_lod==0 means the
         * runtime left the reset value: treat as the full chain. */
        uint32_t m = t->width > t->height ? t->width : t->height;
        int chain = 0, base, maxl;
        while (m) { chain++; m >>= 1; }
        if (chain < 1) chain = 1;
        base = (int)t->min_lod < chain ? (int)t->min_lod : chain - 1;
        maxl = !t->max_lod ? chain - 1
               : ((int)t->max_lod < chain ? (int)t->max_lod : chain - 1);
        if (maxl < base) maxl = base;
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, base);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, maxl);
    }
}

static GLuint texture_for(const Nv2aTexture *t)
{
    int i, slot = -1;
    GlSurf *sf = surf_find(t->offset, t->width, t->height);

    if (sf) {
        /* The title samples a surface it rendered into: the pixels are in
         * that surface's FBO texture, not in guest RAM (the back end never
         * wrote them there). Dimensions must match the render target; a
         * guest texture that merely shares the address at another size is
         * decoded below as before. */
        GLuint id = sf->tex;
        if (sf == s_cur_surf) {
            /* Sampling the surface being rendered into: copy it out first
             * (a feedback loop is undefined behaviour in GL). */
            if (s_copy_fbo && (s_copy_w != sf->w || s_copy_h != sf->h)) {
                glDeleteFramebuffers(1, &s_copy_fbo);
                glDeleteTextures(1, &s_copy_tex);
                s_copy_fbo = s_copy_tex = 0;
            }
            if (!s_copy_fbo) {
                glGenTextures(1, &s_copy_tex);
                glBindTexture(GL_TEXTURE_2D, s_copy_tex);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)sf->w,
                             (GLsizei)sf->h, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                             NULL);
                glGenFramebuffers(1, &s_copy_fbo);
                glBindFramebuffer(GL_FRAMEBUFFER, s_copy_fbo);
                glFramebufferTexture2D(GL_FRAMEBUFFER,
                                       GL_COLOR_ATTACHMENT0,
                                       GL_TEXTURE_2D, s_copy_tex, 0);
                s_copy_w = sf->w; s_copy_h = sf->h;
            }
            glBindFramebuffer(GL_READ_FRAMEBUFFER, sf->fbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s_copy_fbo);
            glBlitFramebuffer(0, 0, (GLsizei)sf->w, (GLsizei)sf->h,
                              0, 0, (GLsizei)sf->w, (GLsizei)sf->h,
                              GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, s_fbo);
            id = s_copy_tex;
        }
        glBindTexture(GL_TEXTURE_2D, id);
        apply_tex_params(t, 1);
        if (getenv("RECOMP_GL_SURFACE_TEX"))
            fprintf(stderr, "  [GL] surface-as-texture %08X (%ux%u)%s\n",
                    sf->va, sf->w, sf->h,
                    sf == s_cur_surf ? " (copied)" : "");
        {
            /* RECOMP_GL_SURF_DUMP=<prefix>: sample the surface texture's
             * actual contents (mean brightness + periodic BMP), to tell
             * "the surface was rendered black" from "the blit sampled
             * black" when a frame comes out black. */
            static const char *dp = (const char *)-1;
            static unsigned hits;
            if (dp == (const char *)-1)
                dp = getenv("RECOMP_GL_SURF_DUMP");
            if (dp && ++hits % 100 == 0) {
                size_t n = (size_t)sf->w * sf->h, k;
                uint8_t *px = (uint8_t *)malloc(n * 4);
                if (px) {
                    unsigned long long sum = 0;
                    glBindTexture(GL_TEXTURE_2D, id);
                    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA,
                                  GL_UNSIGNED_BYTE, px);
                    for (k = 0; k < n; k++)
                        sum += px[k * 4] + px[k * 4 + 1] + px[k * 4 + 2];
                    fprintf(stderr, "  [GL] surftex %08X mean=%llu (of 765)\n",
                            sf->va, n ? sum / n : 0);
                    if (hits % 1000 == 0) {
                        char path[512];
                        snprintf(path, sizeof path, "%s_%08X_%u.bmp", dp,
                                 sf->va, hits);
                        FILE *f = fopen(path, "wb");
                        if (f) {
                            uint32_t y, x, row = sf->w * 3, pad = row & 3;
                            uint8_t hdr[54] = {0};
                            hdr[0] = 'B'; hdr[1] = 'M';
                            *(uint32_t *)(hdr + 2) = 54 + (row + pad) * 0 +
                                sf->h * (row + (pad ? 4 - pad : 0));
                            *(uint32_t *)(hdr + 10) = 54;
                            *(uint32_t *)(hdr + 14) = 40;
                            *(int32_t *)(hdr + 18) = (int32_t)sf->w;
                            *(int32_t *)(hdr + 22) = (int32_t)sf->h;
                            *(uint16_t *)(hdr + 26) = 1;
                            *(uint16_t *)(hdr + 28) = 24;
                            fwrite(hdr, 1, 54, f);
                            for (y = 0; y < sf->h; y++) {
                                const uint8_t *r = px + (size_t)y * sf->w * 4;
                                for (x = 0; x < sf->w; x++) {
                                    uint8_t bgr[3] = { r[x*4+2], r[x*4+1], r[x*4] };
                                    fwrite(bgr, 1, 3, f);
                                }
                                if (pad) { uint8_t z[3] = {0,0,0}; fwrite(z, 1, 4 - pad, f); }
                            }
                            fclose(f);
                        }
                    }
                    free(px);
                }
            }
        }
        return id;
    }
    uint32_t *argb;
    size_t texels = (size_t)t->width * t->height, k;

    for (i = 0; i < s_texture_count; i++) {
        GlTex *e = &s_textures[i];
        if (e->offset == t->offset && e->color == t->color
         && e->width == t->width && e->height == t->height
         && e->pitch == t->pitch && e->palette == t->palette) {
            /* Same descriptor, maybe new pixels: a title that streams
             * frames through one texture (Bink) rewrites it in place, so
             * the descriptor alone cannot say the upload is still valid.
             * Already validated this frame: skip the re-hash (a texture
             * can be bound by many batches per flip). */
            if (e->used == s_frame) {
                glBindTexture(GL_TEXTURE_2D, e->id);
                apply_tex_params(t, 0);
                return e->id;
            }
            if (nv2a_backend_texture_hash(t) == e->hash) {
                e->used = s_frame;
                glBindTexture(GL_TEXTURE_2D, e->id);
                apply_tex_params(t, 0);
                return e->id;
            }
            slot = i;   /* stale: re-decode into this slot below */
            break;
        }
    }

    /* New texture: decode it the way the CPU sampler would. This is where a
     * title's swizzled and block-compressed pages become ordinary pixels. */
    if (!texels || texels > (size_t)4096 * 4096)
        return 0;
    if (s_tex_scratch_cap < texels * 4) {
        uint8_t *n = (uint8_t *)realloc(s_tex_scratch, texels * 4);
        if (!n)
            return 0;
        s_tex_scratch = n;
        s_tex_scratch_cap = texels * 4;
    }
    argb = (uint32_t *)s_tex_scratch;   /* filled, then converted in place */
    if (!nv2a_backend_decode_texture(t, argb))
        return 0;
    if (getenv("RECOMP_GL_TEX_LOG")) {
        unsigned long long sum = 0;
        size_t k2;
        for (k2 = 0; k2 < texels; k2++) {
            uint32_t v = argb[k2];
            sum += ((v >> 16) & 0xFF) + ((v >> 8) & 0xFF) + (v & 0xFF);
        }
        fprintf(stderr, "  [GL] upload %08X %ux%u fmt=%02X mean=%llu flip=%u\n",
                t->offset, t->width, t->height, t->color,
                texels ? sum / texels : 0, s_flip_no);
    }
    for (k = texels; k-- > 0; ) {
        uint32_t v = argb[k];
        s_tex_scratch[k * 4 + 0] = (uint8_t)(v >> 16);
        s_tex_scratch[k * 4 + 1] = (uint8_t)(v >> 8);
        s_tex_scratch[k * 4 + 2] = (uint8_t)(v);
        s_tex_scratch[k * 4 + 3] = (uint8_t)(v >> 24);
    }

    /* Evict the least recently used, or make a new entry. A stale hit
     * above already chose its slot; re-uploading into the existing GL
     * texture replaces its contents. */
    if (slot < 0) {
        if (s_texture_count < GL_TEX_MAX) {
            slot = s_texture_count++;
        } else {
            uint32_t oldest = 0xFFFFFFFFu;
            for (i = 0; i < GL_TEX_MAX; i++) {
                if (s_textures[i].used < oldest) {
                    oldest = s_textures[i].used;
                    slot = i;
                }
            }
            glDeleteTextures(1, &s_textures[slot].id);
        }
    }
    {
        GlTex *e = &s_textures[slot];
        int fresh = !(slot < s_texture_count && e->id != 0
                      && e->offset == t->offset && e->color == t->color
                      && e->width == t->width && e->height == t->height
                      && e->pitch == t->pitch && e->palette == t->palette);
        e->offset = t->offset; e->color = t->color;
        e->width = t->width; e->height = t->height;
        e->pitch = t->pitch; e->levels = t->levels; e->filter = t->filter;
        e->palette = t->palette;
        e->used = s_frame;
        e->hash = nv2a_backend_texture_hash(t);
        if (fresh)
            glGenTextures(1, &e->id);
        glBindTexture(GL_TEXTURE_2D, e->id);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, (GLsizei)t->width,
                     (GLsizei)t->height, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                     s_tex_scratch);
        {
            static const char *no_mip_env;
            if (!no_mip_env)
                no_mip_env = getenv("RECOMP_GL_NO_MIPMAP") ? "1" : "";
            if (gl_min_is_mipmapped(t->filter) && !no_mip_env[0])
                glGenerateMipmap(GL_TEXTURE_2D);
        }
        apply_tex_params(t, 0);
        return e->id;
    }
}

/* ── Back end callbacks ──────────────────────────────────────────────── */

static void gl_clear(const Nv2aSurface *s, const Nv2aRenderState *rs,
                     uint32_t flags, uint32_t argb, uint32_t zstencil)
{
    GLbitfield bits = 0;

    if (!init_context() || !ensure_fbo(s->color_va, s->width, s->height))
        return;
    {
        static const char *cl = (const char *)-1;
        static unsigned clogged;
        if (cl == (const char *)-1)
            cl = getenv("RECOMP_GL_CLEAR_LOG");
        if (cl && clogged++ < 60000)
            fprintf(stderr, "  [GLCLEAR] flip=%u drawseq=%u va=%08X surf=%ux%u rect=%u,%u %ux%u flags=%X argb=%08X\n",
                    s_flip_no, s_draw_seq, s->color_va, s->width, s->height,
                    s->clear_x, s->clear_y,
                    s->clear_w, s->clear_h, flags, argb);
        if (argb == 0xFF80FFFFu)
            s_cyan_this_flip = 1;
    }
    gl_invalidate_run();
    glBindFramebuffer(GL_FRAMEBUFFER, s_fbo);
    glViewport(0, 0, (GLsizei)s_fbo_w, (GLsizei)s_fbo_h);
    glDisable(GL_SCISSOR_TEST);

    s_depth_min = rs->depth_min;
    s_depth_max = rs->depth_max;
    if (!(s_depth_max > s_depth_min && s_depth_max <= 1.5f)) {
        s_depth_min = 0.0f;
        s_depth_max = 1.0f;
    }

    if (flags & 0xF0) {
        glClearColor(((argb >> 16) & 0xFF) / 255.0f,
                     ((argb >> 8) & 0xFF) / 255.0f,
                     (argb & 0xFF) / 255.0f,
                     ((argb >> 24) & 0xFF) / 255.0f);
        bits |= GL_COLOR_BUFFER_BIT;
    }
    if (flags & 0x1) {
        uint32_t z = (zstencil >> 8) & 0xFFFFFF;
        double d = (double)z / 16777215.0;
        glClearDepth(s_depth_min + (s_depth_max - s_depth_min) * d);
        glDepthMask(GL_TRUE);
        bits |= GL_DEPTH_BUFFER_BIT;
    }
    if (flags & 0x2) {
        glClearStencil((GLint)(zstencil & 0xFF));
        glStencilMask(0xFF);
        bits |= GL_STENCIL_BUFFER_BIT;
    }
    /* Hardware clears CLEAR_RECT only (Xemu: rect clamped to the
     * surface, xmin=min(xmin,w-1), xmax=max(xmin,min(xmax,w-1))).
     * Clearing the whole FBO here wiped scenes when the guest cleared
     * a sub-rect mid-frame (RESUME panel: interior painted with the
     * clear colour over the composited scene). The rect arrives in
     * logical pixels; the FBO may be AA- and/or render-scale-sized.
     * Partial-channel colour clears go through the colour mask. */
    {
        uint32_t lw = s->width / (s->aa_sx ? s->aa_sx : 1);
        uint32_t lh = s->height / (s->aa_sy ? s->aa_sy : 1);
        uint32_t cx = s->clear_x, cy = s->clear_y;
        uint32_t cw = s->clear_w, ch = s->clear_h;
        if (lw && lh) {
            uint32_t x1, y1;
            if (cx > lw - 1) cx = lw - 1;
            if (cy > lh - 1) cy = lh - 1;
            x1 = cx + cw; if (x1 > lw) x1 = lw; if (x1 < cx) x1 = cx;
            y1 = cy + ch; if (y1 > lh) y1 = lh; if (y1 < cy) y1 = cy;
            cw = x1 - cx; ch = y1 - cy;
            if ((bits & GL_COLOR_BUFFER_BIT) && (flags & 0xF0) != 0xF0)
                glColorMask((flags & 0x10) != 0, (flags & 0x20) != 0,
                            (flags & 0x40) != 0, (flags & 0x80) != 0);
            if (bits) {
                float fx = (float)s_fbo_w / (float)lw;
                float fy = (float)s_fbo_h / (float)lh;
                GLint sx = (GLint)(cx * fx);
                GLint sw = (GLint)(cw * fx + 0.5f);
                GLint sh = (GLint)(ch * fy + 0.5f);
                /* Guest y grows downward; GL scissor origin is bottom. */
                GLint sy = (GLint)s_fbo_h - (GLint)((cy + ch) * fy + 0.5f);
                if (sw > 0 && sh > 0) {
                    glEnable(GL_SCISSOR_TEST);
                    glScissor(sx, sy, sw, sh);
                    glClear(bits);
                }
            }
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        } else if (bits) {
            glClear(bits);
        }
    }
    glDisable(GL_SCISSOR_TEST);

    /* Sibling-size FBOs at the same VA share the guest's one zeta
     * buffer on hardware: the guest's clear (issued at the panel
     * size) resets depth for the scene pass at the other size too.
     * Without this the scene FBO keeps last frame's depth and the
     * redrawn scene depth-fails everywhere (solid clear colour in
     * the 1278 pass copied over the panel by blit-sync). */
    if (bits & (GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)) {
        int i;
        GLbitfield dbits = bits & (GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        if (flags & 0x1) {
            uint32_t z = (zstencil >> 8) & 0xFFFFFF;
            glClearDepth(s_depth_min
                         + (s_depth_max - s_depth_min) * ((double)z / 16777215.0));
            glDepthMask(GL_TRUE);
        }
        if (flags & 0x2) {
            glClearStencil((GLint)(zstencil & 0xFF));
            glStencilMask(0xFF);
        }
        for (i = 0; i < s_surf_count; i++) {
            GlSurf *sf = &s_surfs[i];
            if (sf->va == s->color_va && sf->fbo && sf->fbo != s_fbo) {
                glBindFramebuffer(GL_FRAMEBUFFER, sf->fbo);
                glViewport(0, 0, (GLsizei)sf->w, (GLsizei)sf->h);
                glClear(dbits);
            }
        }
        glBindFramebuffer(GL_FRAMEBUFFER, s_fbo);
        glViewport(0, 0, (GLsizei)s_fbo_w, (GLsizei)s_fbo_h);
    }

    /* Do not let a clear leave the pipeline in a masked state for the next
     * batch; draw() sets everything it depends on anyway. */
    glDepthMask(GL_TRUE);
    s_clear_depth_raw = 0;
}

static GLenum blend_factor(uint32_t f)
{
    /* NV2A keeps D3D8's blend factors in the OpenGL enumerant space; the
     * values pass through except for the few D3D-only ones. */
    switch (f) {
    case 0x0000: return GL_ZERO;
    case 0x0001: return GL_ONE;
    case 0x0300: return GL_SRC_COLOR;
    case 0x0301: return GL_ONE_MINUS_SRC_COLOR;
    case 0x0302: return GL_SRC_ALPHA;
    case 0x0303: return GL_ONE_MINUS_SRC_ALPHA;
    case 0x0304: return GL_DST_ALPHA;
    case 0x0305: return GL_ONE_MINUS_DST_ALPHA;
    case 0x0306: return GL_DST_COLOR;
    case 0x0307: return GL_ONE_MINUS_DST_COLOR;
    case 0x0308: return GL_SRC_ALPHA_SATURATE;
    case 0x8001: return GL_CONSTANT_COLOR;
    case 0x8002: return GL_ONE_MINUS_CONSTANT_COLOR;
    case 0x8003: return GL_CONSTANT_ALPHA;
    case 0x8004: return GL_ONE_MINUS_CONSTANT_ALPHA;
    default:     return GL_ONE;
    }
}

static GLenum compare_func(uint32_t f)
{
    switch (f) {
    case 0x0200: return GL_NEVER;
    case 0x0201: return GL_LESS;
    case 0x0202: return GL_EQUAL;
    case 0x0203: return GL_LEQUAL;
    case 0x0204: return GL_GREATER;
    case 0x0205: return GL_NOTEQUAL;
    case 0x0206: return GL_GEQUAL;
    case 0x0207: return GL_ALWAYS;
    default:     return GL_ALWAYS;
    }
}

static GLenum stencil_op(uint32_t o)
{
    switch (o) {
    case 0x0000: return GL_ZERO;
    case 0x1E00: return GL_KEEP;
    case 0x1E01: return GL_REPLACE;
    case 0x1E02: return GL_INCR;
    case 0x1E03: return GL_DECR;
    case 0x150A: return GL_INVERT;
    case 0x8507: return GL_INCR_WRAP;
    case 0x8508: return GL_DECR_WRAP;
    default:     return GL_KEEP;
    }
}

/* Read back an FBO (render-pixel size w*h) to a BMP. */
static void dump_fbo_file(GLuint fbo, uint32_t w, uint32_t h, const char *path)
{
    size_t need = (size_t)w * h * 4;
    uint8_t *px = (uint8_t *)malloc(need);
    FILE *f;
    if (!px)
        return;
    glFinish();
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, (GLsizei)w, (GLsizei)h, GL_RGBA, GL_UNSIGNED_BYTE, px);
    f = fopen(path, "wb");
    if (f) {
        uint32_t y, x, rowpx = w * 3, pad = rowpx & 3;
        uint8_t hdr[54] = {0};
        hdr[0] = 'B'; hdr[1] = 'M';
        *(uint32_t *)(hdr + 2) = 54 + h * (rowpx + (pad ? 4 - pad : 0));
        *(uint32_t *)(hdr + 10) = 54;
        *(uint32_t *)(hdr + 14) = 40;
        *(int32_t *)(hdr + 18) = (int32_t)w;
        *(int32_t *)(hdr + 22) = (int32_t)h;
        *(uint16_t *)(hdr + 26) = 1;
        *(uint16_t *)(hdr + 28) = 24;
        fwrite(hdr, 1, 54, f);
        for (y = 0; y < h; y++) {
            const uint8_t *r = px + (size_t)y * w * 4;
            for (x = 0; x < w; x++) {
                uint8_t bgr[3] = { r[x*4+2], r[x*4+1], r[x*4] };
                fwrite(bgr, 1, 3, f);
            }
            if (pad) { uint8_t z[3] = {0,0,0}; fwrite(z, 1, 4 - pad, f); }
        }
        fclose(f);
        fprintf(stderr, "  [GL] surface dump %s (%ux%u)\n", path, w, h);
    }
    free(px);
}

static void gl_draw(const Nv2aSurface *s, const Nv2aBatch *b)
{
    const Nv2aRenderState *r = b->state;
    float zscale, zoff, zmax = 0.0f;
    uint32_t i;

    if (!init_context() || !ensure_fbo(s->color_va, s->width, s->height))
        return;
    gl_invalidate_run();
    if (b->count < 3 || !b->vertices)
        return;
    s_last_aa_x = s->aa_sx ? s->aa_sx : 1;
    s_last_aa_y = s->aa_sy ? s->aa_sy : 1;
    s_draw_seq++;

    glBindFramebuffer(GL_FRAMEBUFFER, s_fbo);
    glViewport(0, 0, (GLsizei)s_fbo_w, (GLsizei)s_fbo_h);

    {
        /* RECOMP_GL_SKIP_FADE=1: drop fullscreen blended quads (the
         * fade-from-black suspect) and log them, to tell a covering
         * pass from a scene that never drew. Diagnostic only. */
        static int skip_fade = -1;
        if (skip_fade < 0)
            skip_fade = getenv("RECOMP_GL_SKIP_FADE") != NULL;
        if (skip_fade && r->blend_enable && !r->depth_test_enable) {
            uint32_t j;
            float lx = b->vertices[0].x, hx = lx, ly = b->vertices[0].y, hy = ly;
            for (j = 1; j < b->count; j++) {
                if (b->vertices[j].x < lx) lx = b->vertices[j].x;
                if (b->vertices[j].x > hx) hx = b->vertices[j].x;
                if (b->vertices[j].y < ly) ly = b->vertices[j].y;
                if (b->vertices[j].y > hy) hy = b->vertices[j].y;
            }
            if (lx <= 0.0f && ly <= 0.0f && hx >= (float)s->width
                && hy >= (float)s->height) {
                fprintf(stderr, "  [GL] SKIP-FULLSCREEN n=%u surf=%08X"
                        " %ux%u tex=%08X blend=%X/%X eq=%X diff0=%08X"
                        " diff1=%08X uv0=(%g,%g)\n",
                        b->count, s->color_va, s->width, s->height,
                        b->texture ? b->texture->offset : 0,
                        r->blend_src, r->blend_dst, r->blend_eq,
                        b->vertices[0].diffuse, b->vertices[1].diffuse,
                        b->vertices[0].u, b->vertices[0].v);
                return;
            }
        }
    }

    /* RECOMP_GL_RHW_VIS: skip the fullscreen additive surface quad
     * (rhw=1, ONE/ONE): it would saturate the vis green channel over
     * the whole frame and hide the scene rhw underneath. */
    {
        static int rhwvis = -1;
        if (rhwvis < 0)
            rhwvis = getenv("RECOMP_GL_RHW_VIS") ? 1 : 0;
        if (rhwvis && s_flip_no > 4000 && b->texture
            && b->texture->offset == 0x804C8000u)
            return;
    }

    /* RECOMP_GL_TRACE=<frame>: the draws of one frame, with bounds and the
     * state that decides whether they can be seen. A white bar where glyphs
     * belong is answered here: an unsampled texture, a blend that is off, or
     * UVs that never left a texel. */
    if (s_trace_frame == -2) {
        const char *t = getenv("RECOMP_GL_TRACE");
        const char *f = getenv("RECOMP_GL_TRACE_FROM");
        const char *n = getenv("RECOMP_GL_TRACE_NEW");
        s_trace_frame = t ? atoi(t) : -1;
        s_trace_from = f ? atoi(f) : -1;
        s_trace_new_after = n ? (int)strtoul(n, NULL, 0) : -1;
    }
    /* RECOMP_GL_TRACE_NEW=<flip>: also trace the first frames that bind a
     * texture never seen before (a new screen's first frame, wherever in
     * flip space the title's pacing puts it). */
    {
        static uint32_t seen[8192];
        static unsigned nseen;
        int fresh = 0;
        if (s_trace_new_after >= 0 && b->texture && b->texture->offset) {
            uint32_t off = b->texture->offset;
            unsigned k;
            for (k = 0; k < nseen; k++)
                if (seen[k] == off)
                    break;
            if (k == nseen) {
                fresh = 1;
                if (nseen < 8192)
                    seen[nseen++] = off;
            }
        }
        if (fresh && (int)s_flip_no >= s_trace_new_after) {
            s_trace_from = (int)s_flip_no;   /* arm the range trace here */
            s_trace_frames = 0;              /* each new texture re-arms */
        }
    }
    {
        int trace_cap = (s_trace_frame < 0 && s_trace_new_after >= 0) ? 30 : 300;
    if (((s_trace_frame >= 0 && (int)s_flip_no == s_trace_frame)
            || (s_trace_from >= 0 && (int)s_flip_no >= s_trace_from
                && s_trace_frames < trace_cap))
            && s_trace_draws < 1000000) {
        if (s_trace_from >= 0 && (int)s_flip_no >= s_trace_from
                && s_trace_draws == 0)
            s_trace_frames++;
        float lo_x = b->vertices[0].x, hi_x = lo_x;
        float lo_y = b->vertices[0].y, hi_y = lo_y;
        float lo_z = b->vertices[0].z, hi_z = lo_z;
        float lo_rhw = b->vertices[0].rhw, hi_rhw = lo_rhw;
        for (i = 1; i < b->count; i++) {
            float x = b->vertices[i].x, y = b->vertices[i].y;
            if (x < lo_x) lo_x = x; if (x > hi_x) hi_x = x;
            if (y < lo_y) lo_y = y; if (y > hi_y) hi_y = y;
            if (b->vertices[i].z < lo_z) lo_z = b->vertices[i].z;
            if (b->vertices[i].z > hi_z) hi_z = b->vertices[i].z;
            if (b->vertices[i].rhw < lo_rhw) lo_rhw = b->vertices[i].rhw;
            if (b->vertices[i].rhw > hi_rhw) hi_rhw = b->vertices[i].rhw;
        }
        fprintf(stderr, "[GLTRACE] flip=%u #%u n=%u xy=(%.0f,%.0f)-(%.0f,%.0f)"
                " z=(%g,%g) rhw=(%g,%g) surf=%08X %ux%u"
                " tex=%s %08X %ux%u fmt=%02X filt=%08X aniso=%u lod=%u/%u uv0=%.1f,%.1f blend=%u %X/%X"
                " atest=%u/%u ztest=%u zfunc=%X zwrite=%u cull=%u/%X/%X sten=%u/%X/%u/%X"
                " mask=%08X zp=%u diff0=%08X diff1=%08X diff3=%08X diff5=%08X count=%u\n",
                s_flip_no, s_trace_draws, b->count, lo_x, lo_y, hi_x, hi_y,
                lo_z, hi_z, lo_rhw, hi_rhw, s->color_va, s->width, s->height,
                b->texture ? "on" : "off",
                b->texture ? b->texture->offset : 0,
                b->texture ? b->texture->width : 0,
                b->texture ? b->texture->height : 0,
                b->texture ? b->texture->color : 0,
                b->texture ? b->texture->filter : 0,
                b->texture ? b->texture->aniso : 0,
                b->texture ? b->texture->min_lod : 0,
                b->texture ? b->texture->max_lod : 0,
                b->texture ? b->vertices[0].u : 0.0f,
                b->texture ? b->vertices[0].v : 0.0f,
                r->blend_enable, r->blend_src, r->blend_dst,
                r->alpha_test_enable, r->alpha_ref,
                r->depth_test_enable, r->depth_func, r->depth_write,
                r->cull_enable, r->cull_face, r->front_face,
                r->stencil_enable, r->stencil_func, r->stencil_ref, r->stencil_func_mask,
                r->color_mask, r->z_perspective, b->vertices[0].diffuse,
                b->count > 1 ? b->vertices[1].diffuse : 0,
                b->count > 3 ? b->vertices[3].diffuse : 0,
                b->count > 5 ? b->vertices[5].diffuse : 0, b->count);
        s_trace_draws++;
    }
    }

    /* Depth values arrive either already in [0,1] (vertex shaders have
     * divided by w) or as Xbox's 24-bit fixed point. One batch never mixes
     * the two, so the largest z says which. */
    for (i = 0; i < b->count; i++)
        if (b->vertices[i].z > zmax)
            zmax = b->vertices[i].z;
    s_depth_min = r->depth_min;
    s_depth_max = r->depth_max;
    if (!(s_depth_max > s_depth_min && s_depth_max <= 1.5f)) {
        s_depth_min = 0.0f;
        s_depth_max = 1.0f;
    }
    if (zmax > 2.0f) {
        zscale = (s_depth_max - s_depth_min) / 16777215.0f;
        zoff = s_depth_min;
    } else {
        zscale = s_depth_max - s_depth_min;
        zoff = s_depth_min;
    }

    glUseProgram(s_prog);
    glUniform2f(s_u_size, (float)s->width, (float)s->height);
    glUniform2f(s_u_z, zscale, zoff);
    {
        static int no_round = -1;
        if (no_round < 0)
            no_round = getenv("RECOMP_GL_NO_ROUND") ? 1 : 0;
        glUniform2f(s_u_aa, (float)(s->aa_sx ? s->aa_sx : 1),
                    (float)(s->aa_sy ? s->aa_sy : 1));
        glUniform1f(s_u_round, no_round ? 0.0f : 1.0f);
    }
    {
        /* RECOMP_GL_NO_<BLEND|DEPTH|STENCIL|ATEST|TEX>, RECOMP_GL_FORCE_WHITE:
         * bisect a black frame between GL state, sampling and the diffuse
         * the executor computed. */
        static int no_blend = -1, no_depth, no_stencil, no_atest, no_tex;
        if (no_blend < 0) {
            no_blend   = getenv("RECOMP_GL_NO_BLEND") != NULL;
            no_depth   = getenv("RECOMP_GL_NO_DEPTH") != NULL;
            no_stencil = getenv("RECOMP_GL_NO_STENCIL") != NULL;
            no_atest   = getenv("RECOMP_GL_NO_ATEST") != NULL;
            no_tex     = getenv("RECOMP_GL_NO_TEX") != NULL;
            glUniform1f(s_u_force_white,
                        getenv("RECOMP_GL_FORCE_WHITE") ? 1.0f : 0.0f);
            glUniform1f(s_u_force_uv,
                        getenv("RECOMP_GL_FORCE_UV") ? 1.0f : 0.0f);
            glUniform1f(s_u_affine_uv,
                        (getenv("RECOMP_GL_AFFINE_UV")
                         && atoi(getenv("RECOMP_GL_AFFINE_UV")) != 0) ? 1.0f : 0.0f);
            glUniform1f(s_u_rhw_vis,
                        getenv("RECOMP_GL_RHW_VIS") ? 1.0f : 0.0f);
            glUniform1f(s_u_quad_diff,
                        getenv("RECOMP_GL_QUAD_DIFF") ? 1.0f : 0.0f);
            {
                const char *he = getenv("RECOMP_GL_HYBRID");
                glUniform1f(s_u_hybrid, (!he || atoi(he) != 0) ? 1.0f : 0.0f);
            }
        }
        (void)no_blend; (void)no_depth; (void)no_stencil; (void)no_atest; (void)no_tex;
    }

    /* Blend. NV2A's factors are GL enumerants, and so are the equations. */
    if (r->blend_enable && !getenv("RECOMP_GL_NO_BLEND")) {
        glEnable(GL_BLEND);
        glBlendFunc(blend_factor(r->blend_src), blend_factor(r->blend_dst));
        switch (r->blend_eq) {
        case 0x8006: glBlendEquation(GL_FUNC_ADD); break;
        case 0x8007: glBlendEquation(GL_FUNC_SUBTRACT); break;
        case 0x8008: glBlendEquation(GL_FUNC_REVERSE_SUBTRACT); break;
        case 0x8009: glBlendEquation(GL_MIN); break;
        case 0x800A: glBlendEquation(GL_MAX); break;
        default:     glBlendEquation(GL_FUNC_ADD); break;
        }
    } else {
        glDisable(GL_BLEND);
    }

    /* Alpha test, moved into the fragment shader: core profile has none. */
    glUniform1i(s_u_alpha_test,
                (r->alpha_test_enable && !getenv("RECOMP_GL_NO_ATEST")) ? 1 : 0);
    glUniform1f(s_u_alpha_ref, (float)(r->alpha_ref & 0xFF) / 255.0f);

    /* Depth. */
    if (r->depth_test_enable && !getenv("RECOMP_GL_NO_DEPTH")) {
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(compare_func(r->depth_func));
    } else {
        glDisable(GL_DEPTH_TEST);
    }
    glDepthMask(r->depth_write ? GL_TRUE : GL_FALSE);
    glEnable(GL_DEPTH_CLAMP);   /* Xemu draw.c: always on */
    /* Polygon offset (decals, road markings, blob shadows): without
     * it coplanar geometry z-fights and the ground appears to tear
     * and glitch whenever the camera moves. */
    if (r->poly_offset_enable && !getenv("RECOMP_GL_NO_POLYOFFSET")) {
        glEnable(GL_POLYGON_OFFSET_FILL);
        {
            /* RECOMP_GL_POLYOFFSET_SCALE: diagnostic multiplier while
             * calibrating NV2A depth-bias units to GL units. */
            static float posc = -1.0f;
            if (posc < 0.0f) {
                const char *e = getenv("RECOMP_GL_POLYOFFSET_SCALE");
                posc = e ? (float)atof(e) : 1.0f;
            }
            glPolygonOffset(r->poly_offset_factor * posc,
                            r->poly_offset_units * posc);
        }
    } else {
        glDisable(GL_POLYGON_OFFSET_FILL);
    }

    /* Stencil. A title that marks pixels in one pass and confines the next
     * to them depends on this surviving between draws. */
    if (r->stencil_enable && !getenv("RECOMP_GL_NO_STENCIL")) {
        glEnable(GL_STENCIL_TEST);
        glStencilFunc(compare_func(r->stencil_func),
                      (GLint)(r->stencil_ref & 0xFF),
                      (GLuint)(r->stencil_func_mask & 0xFF));
        glStencilMask((GLuint)(r->stencil_write_mask & 0xFF));
        glStencilOp(stencil_op(r->stencil_fail),
                    stencil_op(r->stencil_zfail),
                    stencil_op(r->stencil_zpass));
    } else {
        glDisable(GL_STENCIL_TEST);
    }

    /* Colour write mask: A 0x01000000, R 0x00010000, G 0x100, B 0x1. */
    glColorMask((r->color_mask & 0x00010000) ? GL_TRUE : GL_FALSE,
                (r->color_mask & 0x00000100) ? GL_TRUE : GL_FALSE,
                (r->color_mask & 0x00000001) ? GL_TRUE : GL_FALSE,
                (r->color_mask & 0x01000000) ? GL_TRUE : GL_FALSE);

    /* Culling. The vertex shader y-flips into GL's coordinate system, which
     * reverses the winding, so the guest's CW/CCW must be swapped here
     * (guest CW 0x900 -> GL_CW): with the executor's consistent strip
     * winding this keeps floors/walls facing the camera instead of
     * culling every strip-built surface. */
    if (r->cull_enable && !getenv("RECOMP_GL_NO_CULL")) {
        glEnable(GL_CULL_FACE);
        glCullFace(r->cull_face == 0x0404 ? GL_FRONT :
                   r->cull_face == 0x0405 ? GL_BACK : GL_FRONT_AND_BACK);
        glFrontFace(r->front_face == 0x0900 ? GL_CW : GL_CCW);
    } else {
        glDisable(GL_CULL_FACE);
    }

    /* Texture stage 0. */
    if (b->texture && !getenv("RECOMP_GL_NO_TEX")) {
        GLuint id = texture_for(b->texture);
        {
            static const char *watch = (const char *)-1;
            if (watch == (const char *)-1)
                watch = getenv("RECOMP_GL_WATCH_TEX");
            if (watch && id && (uint32_t)strtoul(watch, NULL, 16) == b->texture->offset) {
                static unsigned shown;
                if (shown++ < 100000) {
                    uint8_t *px = (uint8_t *)malloc((size_t)b->texture->width * b->texture->height * 4);
                    unsigned long long sum = 0; size_t k3, n3 = (size_t)b->texture->width * b->texture->height;
                    glBindTexture(GL_TEXTURE_2D, id);
                    if (px) {
                        unsigned long long asum = 0;
                        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
                        for (k3 = 0; k3 < n3; k3++) {
                            sum += px[k3*4] + px[k3*4+1] + px[k3*4+2];
                            asum += px[k3*4+3];
                        }
                        fprintf(stderr, "  [GL] WATCHALPHA %08X alphamean=%llu\n",
                                b->texture->offset, n3 ? asum / n3 : 0);
                        if (shown == 1) {
                            /* Dump RGBA as BMP (alpha in the file's
                             * unused byte is dropped; also log alpha
                             * histogram buckets). */
                            char path[512];
                            FILE *f;
                            unsigned ab[4] = {0,0,0,0};
                            for (k3 = 0; k3 < n3; k3++) ab[px[k3*4+3] >> 6]++;
                            fprintf(stderr, "  [GL] WATCHALPHA %08X buckets a0-63=%u a64-127=%u a128-191=%u a192-255=%u\n",
                                    b->texture->offset, ab[0], ab[1], ab[2], ab[3]);
                            snprintf(path, sizeof path,
                                     "/tmp/hr-investigate/watch_%08X.bmp",
                                     b->texture->offset);
                            f = fopen(path, "wb");
                            if (f) {
                                uint32_t y, x, rowpx = b->texture->width * 4, pad = rowpx & 3;
                                uint8_t hdr[54] = {0};
                                hdr[0] = 'B'; hdr[1] = 'M';
                                *(uint32_t *)(hdr + 2) = 54 + b->texture->height * (rowpx + (pad ? 4 - pad : 0));
                                *(uint32_t *)(hdr + 10) = 54;
                                *(uint32_t *)(hdr + 14) = 40;
                                *(int32_t *)(hdr + 18) = (int32_t)b->texture->width;
                                *(int32_t *)(hdr + 22) = (int32_t)b->texture->height;
                                *(uint16_t *)(hdr + 26) = 1;
                                *(uint16_t *)(hdr + 28) = 32;
                                fwrite(hdr, 1, 54, f);
                                for (y = 0; y < b->texture->height; y++) {
                                    const uint8_t *r = px + y * (size_t)b->texture->width * 4;
                                    for (x = 0; x < b->texture->width; x++) {
                                        uint8_t bgra[4] = { r[x*4+2], r[x*4+1], r[x*4], r[x*4+3] };
                                        fwrite(bgra, 1, 4, f);
                                    }
                                    if (pad) { uint8_t z[3] = {0,0,0}; fwrite(z, 1, 4 - pad, f); }
                                }
                                fclose(f);
                                fprintf(stderr, "  [GL] WATCHDUMP %s\n", path);
                            }
                        }
                        free(px);
                    }
                    fprintf(stderr, "  [GL] WATCH %08X id=%u %ux%u fmt=%02X uv0=(%g,%g) addr=%u/%u texmean=%llu flip=%u\n",
                            b->texture->offset, id, b->texture->width, b->texture->height,
                            b->texture->color, b->vertices[0].u, b->vertices[0].v,
                            b->texture->addr_u, b->texture->addr_v,
                            n3 ? sum / n3 : 0, s_flip_no);
                }
            }
        }
        if (id) {
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, id);
            glUniform1i(s_u_tex, 0);
            glUniform2f(s_u_tex_size, (float)b->texture->width,
                        (float)b->texture->height);
            glUniform1i(s_u_use_tex, 1);
            {
                /* Software aniso taps: guest-requested anisotropy for
                 * mipmapped textures (macOS GL exposes no EXT aniso). */
                static float force = -1.0f;
                static float sw_aniso_max = -1.0f;
                float taps = 1.0f;
                if (force < 0.0f) {
                    const char *e = getenv("RECOMP_GL_ANISO");
                    force = e ? (float)atof(e) : 0.0f;
                }
                if (sw_aniso_max < 0.0f) {
                    /* macOS OpenGL lacks EXT_texture_filter_anisotropic, so
                     * guest-requested 4x filtering was four texture samples
                     * per pixel in software. Keep the default affordable;
                     * users can raise it for image quality with the override. */
                    const char *e = getenv("RECOMP_GL_SW_ANISO_MAX");
                    sw_aniso_max = e ? (float)atof(e) : 2.0f;
                    if (sw_aniso_max < 1.0f) sw_aniso_max = 1.0f;
                    if (sw_aniso_max > 8.0f) sw_aniso_max = 8.0f;
                }
                if (force > 0.0f)
                    taps = force;
                else if (gl_min_is_mipmapped(b->texture->filter) && b->texture->aniso > 1) {
                    /* Hardware aniso where the device offers it
                     * (Linux/Windows GL); bounded software taps only where
                     * it does not (macOS GL has no EXT aniso). */
                    static int hw_checked = -1;
                    if (hw_checked < 0) {
                        float mx = 0.0f;
                        glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &mx);
                        hw_checked = (mx > 1.0f && glGetError() == GL_NO_ERROR) ? 1 : 0;
                    }
                    if (!hw_checked) {
                        float requested = (float)b->texture->aniso;
                        taps = requested < sw_aniso_max ? requested : sw_aniso_max;
                    }
                }
                if (taps > 8.0f) taps = 8.0f;
                glUniform1f(s_u_aniso, taps);
                {
                    static float lod_ov = -2.0f;
                    if (lod_ov == -2.0f) {
                        const char *e = getenv("RECOMP_GL_LOD_OVERRIDE");
                        lod_ov = e ? (float)atof(e) : -1.0f;
                    }
                    glUniform1f(s_u_lod_override, lod_ov);
                }
            }
        } else {
            glUniform1i(s_u_use_tex, 0);
        }
    } else {
        glUniform1i(s_u_use_tex, 0);
    }

    glBindVertexArray(s_vao);
    glBindBuffer(GL_ARRAY_BUFFER, s_vbo);
    glBufferData(GL_ARRAY_BUFFER,
                 (GLsizeiptr)b->count * (GLsizeiptr)sizeof(Nv2aVertex),
                 b->vertices, GL_STREAM_DRAW);
    {
        /* RECOMP_GL_VBO_TRACE=1: read back the first verts of big draws
         * and compare with the CPU array (data vs delivery split). */
        static const char *vt = (const char *)-1;
        static int vleft;
        if (vt == (const char *)-1) {
            vt = getenv("RECOMP_GL_VBO_TRACE");
            vleft = vt ? 8 : 0;
        }
        if (vt && vleft > 0 && b->count > 2500 && s_flip_no > 8000
            && b->texture && b->texture->offset >= 0x81C00000u) {
            float gpuv[3][7];
            GLint en3 = 0, loc = glGetAttribLocation(s_prog, "aRhw");
            glGetVertexAttribiv(3, GL_VERTEX_ATTRIB_ARRAY_ENABLED, &en3);
            glGetBufferSubData(GL_ARRAY_BUFFER, 0, sizeof gpuv, gpuv);
            vleft--;
            fprintf(stderr,
                "  [VBOTRACE] flip=%u n=%u aRhwLoc=%d en3=%d CPU v0=(%.4g %.4g %.4g rhw=%.4g u=%.4g) GPU v0raw=(%.4g %.4g %.4g %.4g u=%.4g) v1raw=(%.4g %.4g %.4g %.4g)\n",
                s_flip_no, b->count, (int)loc, (int)en3,
                b->vertices[0].x, b->vertices[0].y, b->vertices[0].z,
                b->vertices[0].rhw, b->vertices[0].u,
                gpuv[0][0], gpuv[0][1], gpuv[0][2], gpuv[0][3], gpuv[0][5],
                gpuv[1][0], gpuv[1][1], gpuv[1][2], gpuv[1][3]);
        }
    }
    {
        /* RECOMP_GL_MID_PANEL=1: dump the target just before the
         * fullscreen additive quad (samples 804C8000) draws -- the
         * surface state after panel tiles, before the additive.
         * Gated on a panel-tile draw earlier in the same flip. */
        static const char *mp2 = (const char *)-1;
        static int pdone;
        static unsigned panel_flip, title_flip;
        if (mp2 == (const char *)-1)
            mp2 = getenv("RECOMP_GL_MID_PANEL");
        if (b->texture && b->texture->offset == 0x8118A000)
            panel_flip = s_flip_no;
        if (b->texture && b->texture->offset == 0x80B37000
            && b->count && b->vertices[0].y > 40.0f && b->vertices[0].y < 120.0f) {
            /* RESUME/NEW GAME title band only (the same atlas draws
             * the title-screen logo lower down). */
            title_flip = s_flip_no;
            s_seen_resume_title = 1;
        }
        if (mp2 && !pdone && panel_flip == s_flip_no
            && title_flip == s_flip_no && b->texture
            && b->texture->offset == 0x804C8000 && s->width == 1280) {
            pdone = 1;
            dump_fbo_file(s_fbo, s_fbo_w, s_fbo_h,
                          "/tmp/hr-investigate/pre_additive.bmp");
        }
        {
            /* One-shot dump just AFTER the center panel tile
             * (811BB000) draws: isolates whether that tile (or the
             * tiles before it) paints the interior cyan. */
            static uint32_t prev_off;
            static int adone;
            if (mp2 && !adone && prev_off == 0x811BB000u && s->width == 1280
                && s_flip_no > 4000) {
                adone = 1;
                dump_fbo_file(s_fbo, s_fbo_w, s_fbo_h,
                              "/tmp/hr-investigate/after_center_tile.bmp");
            }
            prev_off = b->texture ? b->texture->offset : 0;
        }
        {
            /* Also dump once just before the first panel-tile draw of
             * a flip (post-blit, pre-tiles state), plus one-shot dumps
             * before the title-texture and fullscreen-icon draws to
             * bracket the painters between blit and flip end. */
            static int tdone;
            static struct { uint32_t off; const char *path; int done; } trigs[5] = {
                { 0x8118A000u, "/tmp/hr-investigate/at_tiles.bmp", 0 },
                { 0x811BB000u, "/tmp/hr-investigate/at_center.bmp", 0 },
                { 0x80B37000u, "/tmp/hr-investigate/at_title.bmp", 0 },
                { 0x81149000u, "/tmp/hr-investigate/at_icon.bmp", 0 },
                { 0x804C8000u, "/tmp/hr-investigate/at_additive.bmp", 0 },
            };
            int ti;
            if (mp2 && b->texture && s_flip_no > 4000 && s->width == 1280) {
                for (ti = 0; ti < 5; ti++) {
                    if (trigs[ti].done || b->texture->offset != trigs[ti].off)
                        continue;
                    /* Icon trigger: only the stretched fullscreen quad. */
                    if (trigs[ti].off == 0x81149000u
                        && !(b->count && b->vertices[0].x < 0.0f))
                        continue;
                    trigs[ti].done = 1;
                    dump_fbo_file(s_fbo, s_fbo_w, s_fbo_h, trigs[ti].path);
                }
            }
            if (mp2 && !tdone && b->texture
                && b->texture->offset == 0x8118A000 && s_flip_no > 4000
                && s->width == 1280) {
                tdone = 1;
                dump_fbo_file(s_fbo, s_fbo_w, s_fbo_h,
                              "/tmp/hr-investigate/pre_tiles.bmp");
            }
        }
    }
    glDrawArrays(GL_TRIANGLES, 0, (GLsizei)b->count);
    {
        /* RECOMP_GL_MIDDUMP=<draw indices csv>:<flip>: dump the target
         * surface right after those draws of one flip, to find where in
         * the frame it goes black. */
        static const char *md = (const char *)-1;
        static unsigned draw_no;
        static unsigned last_flip = 0xFFFFFFFFu;
        static unsigned title_seen_flip;
        static unsigned char dumped_once[1024];
        if (md == (const char *)-1)
            md = getenv("RECOMP_GL_MIDDUMP");
        if (s_flip_no != last_flip) { last_flip = s_flip_no; draw_no = 0; }
        draw_no++;
        if (b->texture && b->texture->offset == 0x80B37000)
            title_seen_flip = s_flip_no;
        if (md) {
            char buf[256];
            unsigned want_flip, want_flip_end;
            strncpy(buf, md, sizeof buf - 1); buf[sizeof buf - 1] = 0;
            {
                char *colon = strrchr(buf, ':');
                int is_want = 0;
                if (colon) {
                    char *dash;
                    want_flip = (unsigned)strtoul(colon + 1, NULL, 10);
                    dash = strchr(colon + 1, '-');
                    want_flip_end = dash ? (unsigned)strtoul(dash + 1, NULL, 10)
                                         : want_flip;
                    *colon = 0;
                    /* Gate: previous flip drew the RESUME title texture
                     * (steady RESUME/NEW GAME), so ranges survive the
                     * flip-count drift of replay/live navigation. */
                    if (s_flip_no >= want_flip && s_flip_no <= want_flip_end
                        && title_seen_flip == s_flip_no - 1 && s_cyan_this_flip) {
                        char *tok = strtok(buf, ",");
                        while (tok) {
                            unsigned dn = (unsigned)atoi(tok);
                            if (dn == draw_no && dn < 1024 && !dumped_once[dn]) {
                                is_want = 1;
                                dumped_once[dn] = 1;
                            }
                            tok = strtok(NULL, ",");
                        }
                    }
                }
                if (is_want) {
                    size_t need = (size_t)s->width * s->height * 4, kk;
                    uint8_t *px = (uint8_t *)malloc(need);
                    if (px) {
                        char path[512];
                        FILE *f;
                        glFinish();
                        glBindFramebuffer(GL_FRAMEBUFFER, s_fbo);
                        glPixelStorei(GL_PACK_ALIGNMENT, 1);
                        glReadPixels(0, 0, (GLsizei)s->width, (GLsizei)s->height,
                                     GL_RGBA, GL_UNSIGNED_BYTE, px);
                        snprintf(path, sizeof path, "/tmp/hr-investigate/mid_%u_%03u.bmp",
                                 s_flip_no, draw_no);
                        f = fopen(path, "wb");
                        if (f) {
                            uint32_t y, x, rowpx = s->width * 3, pad = rowpx & 3;
                            uint8_t hdr[54] = {0};
                            hdr[0] = 'B'; hdr[1] = 'M';
                            *(uint32_t *)(hdr + 2) = 54 + s->height * (rowpx + (pad ? 4 - pad : 0));
                            *(uint32_t *)(hdr + 10) = 54;
                            *(uint32_t *)(hdr + 14) = 40;
                            *(int32_t *)(hdr + 18) = (int32_t)s->width;
                            *(int32_t *)(hdr + 22) = (int32_t)s->height;
                            *(uint16_t *)(hdr + 26) = 1;
                            *(uint16_t *)(hdr + 28) = 24;
                            fwrite(hdr, 1, 54, f);
                            for (y = 0; y < s->height; y++) {
                                const uint8_t *r = px + (size_t)y * s->width * 4;
                                for (x = 0; x < s->width; x++) {
                                    uint8_t bgr[3] = { r[x*4+2], r[x*4+1], r[x*4] };
                                    fwrite(bgr, 1, 3, f);
                                }
                                if (pad) { uint8_t z[3] = {0,0,0}; fwrite(z, 1, 4 - pad, f); }
                            }
                            fclose(f);
                            fprintf(stderr, "  [GL] middump %s after draw %u flip %u\n", path, draw_no, s_flip_no);
                        }
                        free(px);
                        (void)kk;
                    }
                }
            }
        }
    }
    /* RECOMP_GL_WATCH_CENTER=1: after each draw of a RESUME flip (the
     * previous flip showed the resume title), read the surface centre
     * texel and log transitions into the cyan clear colour. Pinpoints
     * the exact draw that paints the panel interior. Diagnostic only:
     * the readback syncs the pipeline, so this runs one flip at a time. */
    {
        static int watch = -1;
        static int watch_flips;
        if (watch < 0)
            watch = getenv("RECOMP_GL_WATCH_CENTER") ? 1 : 0;
        if (watch && s_was_resume_title && s->width == 1280
            && s_cyan_this_flip && watch_flips < 6) {
            static int was_cyan = -1;
            static unsigned last_watch_flip = 0xFFFFFFFFu;
            unsigned char px[4];
            glFinish();
            glBindFramebuffer(GL_FRAMEBUFFER, s_fbo);
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
            glReadPixels((GLint)(s_fbo_w / 2), (GLint)(s_fbo_h / 2), 1, 1,
                         GL_RGBA, GL_UNSIGNED_BYTE, px);
            {
                int cyan = (px[0] == 128 && px[1] == 255 && px[2] == 255);
                if (s_flip_no != last_watch_flip) {
                    last_watch_flip = s_flip_no;
                    was_cyan = -1;
                    watch_flips++;
                }
                if (was_cyan != cyan) {
                    float lx = 0, hx = 0, ly = 0, hy = 0;
                    uint32_t j;
                    was_cyan = cyan;
                    for (j = 0; j < b->count; j++) {
                        if (!j || b->vertices[j].x < lx) lx = b->vertices[j].x;
                        if (!j || b->vertices[j].x > hx) hx = b->vertices[j].x;
                        if (!j || b->vertices[j].y < ly) ly = b->vertices[j].y;
                        if (!j || b->vertices[j].y > hy) hy = b->vertices[j].y;
                    }
                    fprintf(stderr,
                        "  [CENTER] flip=%u drawseq=%u %s px=(%u,%u,%u,%u)"
                        " tex=%08X blend=%u %X/%X atest=%u/%u diff0=%08X"
                        " uv0=(%g,%g) n=%u xy=(%.0f,%.0f)-(%.0f,%.0f)\n",
                        s_flip_no, s_draw_seq, cyan ? "->CYAN" : "->scene",
                        px[0], px[1], px[2], px[3],
                        b->texture ? b->texture->offset : 0,
                        r->blend_enable, r->blend_src, r->blend_dst,
                        r->alpha_test_enable, r->alpha_ref,
                        b->count ? b->vertices[0].diffuse : 0,
                        b->count ? b->vertices[0].u : 0.0f,
                        b->count ? b->vertices[0].v : 0.0f, b->count,
                        lx, ly, hx, hy);
                    if (cyan) {
                        static int cdone;
                        if (!cdone) {
                            cdone = 1;
                            fprintf(stderr, "  [CENTER] surf gw=%u gh=%u fbo=%ux%u va=%08X\n",
                                    s_cur_surf ? s_cur_surf->gw : 0,
                                    s_cur_surf ? s_cur_surf->gh : 0,
                                    s_fbo_w, s_fbo_h, s_cur_surf_va);
                            dump_fbo_file(s_fbo, s_fbo_w, s_fbo_h,
                                          "/tmp/hr-investigate/center_cyan.bmp");
                        }
                    }
                }
            }
        }
    }
    glBindVertexArray(0);
}

static void gl_flip(void)
{
    uint32_t w, h, y;
    size_t need;

    if (!s_ready || !s_fbo)
        return;
    s_frame++;  /* texture-cache LRU clock; was never advanced, so every
                   entry looked equally old and eviction always took slot 0 */
    w = s_fbo_w;
    h = s_fbo_h;
    need = (size_t)w * h * 4;
    if (!w || !h)
        return;
    if (s_readback_cap < need) {
        uint8_t *n = (uint8_t *)realloc(s_readback, need);
        if (!n)
            return;
        s_readback = n;
        s_readback_cap = need;
    }

    glBindFramebuffer(GL_FRAMEBUFFER, s_fbo);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    /* Triple-buffered PBO readback: issue this flip's read into one PBO
     * without waiting, then collect the read from two flips ago. A
     * synchronous glReadPixels stalls the whole GPU pipeline every flip
     * (it was ~30% of the ack thread), and waiting on last flip's fence
     * still serializes the pipeline when the ack thread runs a flip behind
     * the presenter; two flips of slack absorbs that. Two frames of
     * display latency is the price; dumps lag by the same. */
    {
        static GLuint pbo[3];
        static GLsync fence[3];
        static size_t pbo_cap;
        static int cur;
        int prev = (cur + 2) % 3;   /* buffer filled two flips ago */
        if (pbo_cap < need) {
            int i;
            for (i = 0; i < 3; i++) {
                if (!pbo[i])
                    glGenBuffers(1, &pbo[i]);
                glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo[i]);
                glBufferData(GL_PIXEL_PACK_BUFFER, (GLsizeiptr)need, NULL,
                             GL_STREAM_READ);
                if (fence[i]) {
                    glDeleteSync(fence[i]);
                    fence[i] = NULL;
                }
            }
            pbo_cap = need;
        }
        if (fence[prev]) {
            glClientWaitSync(fence[prev],
                             0,
                             (GLuint64)1000000000ULL);
            glDeleteSync(fence[prev]);
            fence[prev] = NULL;
            glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo[prev]);
            glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 0, (GLsizeiptr)need,
                               s_readback);
        } else if (s_frame > 1) {
            /* First collected frame may be partial after a resize; the
             * buffer was zeroed by the realloc path's caller contract
             * only on first alloc -- memset for safety on resize. */
            memset(s_readback, 0, need);
        }
        glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo[cur]);
        glReadPixels(0, 0, (GLsizei)w, (GLsizei)h, GL_RGBA,
                     GL_UNSIGNED_BYTE, NULL);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        fence[cur] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        cur = (cur + 1) % 3;
    }

    /* GL's origin is bottom-left, the window's top-left: turn the rows
     * around once, here, rather than making every consumer remember. */
    for (y = 0; y < h / 2; y++) {
        uint8_t *a = s_readback + (size_t)y * w * 4;
        uint8_t *c = s_readback + (size_t)(h - 1 - y) * w * 4;
        size_t k;
        for (k = 0; k < (size_t)w * 4; k++) {
            uint8_t t = a[k];
            a[k] = c[k];
            c[k] = t;
        }
    }
    s_frame_w = w;
    s_frame_h = h;
    /* Logical size: the clip rectangle divided by the anti-aliasing factor.
     * A 1280x480 AA surface is a 640x480 image; showing it as 1280x480 made
     * every frame look half size (and squeezed) in a 2x window. */
    {
        uint32_t ax = s_last_aa_x ? s_last_aa_x : 1;
        uint32_t ay = s_last_aa_y ? s_last_aa_y : 1;
        s_frame_lw = w / ax;
        s_frame_lh = h / ay;
        if (!s_frame_lw) s_frame_lw = w;
        if (!s_frame_lh) s_frame_lh = h;
    }

    /* RECOMP_GL_DUMP=<prefix>: write a frame out as a BMP, for looking at a
     * run on a machine you are not sitting at. RECOMP_GL_DUMP_EVERY=n picks
     * the interval (default 60 flips) and RECOMP_GL_DUMP_MAX caps the files
     * (default 8) so a long run does not fill a directory. */
    {
        static const char *prefix = (const char *)-1;
        static unsigned every, seq, max;
        static uint64_t flips;
        if (prefix == (const char *)-1) {
            prefix = getenv("RECOMP_GL_DUMP");
            every = getenv("RECOMP_GL_DUMP_EVERY")
                  ? (unsigned)atoi(getenv("RECOMP_GL_DUMP_EVERY")) : 60;
            max = getenv("RECOMP_GL_DUMP_MAX")
                ? (unsigned)atoi(getenv("RECOMP_GL_DUMP_MAX")) : 8;
        }
        if (prefix && *prefix && every && max && ++flips % every == 0
                && seq < max) {
            char path[512];
            uint32_t row_bytes = w * 3, pad = (4 - (row_bytes & 3)) & 3;
            uint32_t filesz = 54 + (row_bytes + pad) * h;
            uint8_t hdr[54];
            FILE *f;
            snprintf(path, sizeof path, "%s%05u.bmp", prefix, seq++);
            f = fopen(path, "wb");
            if (f) {
                memset(hdr, 0, sizeof hdr);
                hdr[0] = 'B'; hdr[1] = 'M';
                memcpy(hdr + 2, &filesz, 4); hdr[10] = 54; hdr[14] = 40;
                memcpy(hdr + 18, &w, 4); memcpy(hdr + 22, &h, 4);
                hdr[26] = 1; hdr[28] = 24;
                fwrite(hdr, 1, sizeof hdr, f);
                for (y = h; y-- > 0; ) {
                    const uint8_t *row = s_readback + (size_t)y * w * 4;
                    uint32_t x;
                    for (x = 0; x < w; x++) {
                        uint8_t bgr[3] = { row[x*4+2], row[x*4+1], row[x*4] };
                        fwrite(bgr, 1, 3, f);
                    }
                    if (pad) { static const uint8_t z[3]; fwrite(z, 1, pad, f); }
                }
                fclose(f);
            }
        }
    }

    xbox_FramebufferWindowPresentRGBA(s_readback, w, h,
                                      s_frame_lw, s_frame_lh);
    {
        /* RECOMP_GL_TRACE_RESUME=1: arm the range trace at the first
         * RESUME flip so a steady-state flip can be traced despite
         * flip-count drift. Diagnostic only. */
        static int tr_resume = -1;
        if (tr_resume < 0)
            tr_resume = getenv("RECOMP_GL_TRACE_RESUME") ? 1 : 0;
        if (tr_resume && s_seen_resume_title && s_trace_from < 0)
            s_trace_from = (int)s_flip_no;
    }
    if (s_seen_resume_title && !s_was_resume_title)
        fprintf(stderr, "  [SCREEN] RESUME-GAME from flip %u\n", s_flip_no);
    else if (!s_seen_resume_title && s_was_resume_title)
        fprintf(stderr, "  [SCREEN] RESUME-GAME end flip %u\n", s_flip_no);
    s_was_resume_title = s_seen_resume_title;
    s_seen_resume_title = 0;
    s_flip_no++;
    s_trace_draws = 0;
    s_draw_seq = 0;
    s_cyan_this_flip = 0;

    /* The menu's pause: this is the guest's own thread, so waiting here stops
     * the title at a frame boundary instead of letting it animate on behind
     * the overlay. */
    xbox_FramebufferWindowPauseGate();
}

static const Nv2aBackend GL_BACKEND = {
    gl_clear,
    gl_draw,
    gl_flip
};

int xbox_Nv2aGlBackendInit(void)
{
    const char *off = getenv("RECOMP_GL_DISABLE");
    const char *want = getenv("RECOMP_GL_BACKEND");

    if (off && *off && *off != '0')
        return 0;
    if (want && *want == '0')
        return 0;

    xbox_FramebufferWindowSetRGBAOwner(1);
    nv2a_backend_register(&GL_BACKEND);
    fprintf(stderr, "  [GL] render back end registered (OpenGL core profile)\n");
    return 1;
}

#else /* not a host with a GL back end */

int xbox_Nv2aGlBackendInit(void) { return 0; }

#endif
