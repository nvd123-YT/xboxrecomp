/*
 * Non-macOS stub for the GL back end registration entry point.
 *
 * nv2a_gl_backend.c is Apple-only today (CGL context creation);
 * other hosts fall back to the executor's CPU rasteriser. This
 * stub keeps the symbol defined so title entry points can call
 * xbox_Nv2aGlBackendInit unconditionally. An EGL/WGL backend can
 * replace it per platform later.
 */
#if !defined(__APPLE__)

int xbox_Nv2aGlBackendInit(void)
{
    return 0;
}

#endif /* !__APPLE__ */
