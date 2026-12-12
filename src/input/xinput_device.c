/**
 * Xbox Input Compatibility Layer
 *
 * Translates the Xbox controller API to a host gamepad backend.
 * Handles the structural differences between the Xbox gamepad
 * (analog buttons as bytes, separate trigger channels) and the host
 * (digital face buttons, trigger axes).
 *
 *   _WIN32 -> Windows XInput
 *   POSIX  -> SDL2 GameController
 */

#include "xinput_xbox.h"
#include "keyboard.h"
#include "mkb_input.h"
#include "../kernel/save_state.h"
#include <stdlib.h>
#include <string.h>

/* Merge the keyboard on top of a pad on port 0 rather than only standing in
 * for a missing one.
 *
 * The first version put the keyboard behind XInput's failure, on the
 * assumption that with nothing plugged in the call would fail. It does
 * not: under Wine XInputGetState returns ERROR_SUCCESS and a gamepad
 * with every button at rest, so the fallback was unreachable and
 * pressing a key did nothing at all.
 *
 * Merging is also the better rule. A real pad keeps working -- its
 * buttons are already in pState and the keyboard only adds to them --
 * and there is no special case left to get wrong. */
static void keyboard_merge(XBOX_INPUT_STATE *pState)
{
    XBOX_INPUT_STATE kb;
    int i;

    if (!xbox_InputKeyboardPoll(&kb))
        return;
    pState->Gamepad.wButtons |= kb.Gamepad.wButtons;
    for (i = 0; i < 8; i++)
        if (kb.Gamepad.bAnalogButtons[i] > pState->Gamepad.bAnalogButtons[i])
            pState->Gamepad.bAnalogButtons[i] = kb.Gamepad.bAnalogButtons[i];
    if (kb.Gamepad.sThumbLX) pState->Gamepad.sThumbLX = kb.Gamepad.sThumbLX;
    if (kb.Gamepad.sThumbLY) pState->Gamepad.sThumbLY = kb.Gamepad.sThumbLY;
    if (kb.Gamepad.sThumbRX) pState->Gamepad.sThumbRX = kb.Gamepad.sThumbRX;
    if (kb.Gamepad.sThumbRY) pState->Gamepad.sThumbRY = kb.Gamepad.sThumbRY;
    /* The input layer records edges, so an unchanged packet number is
     * read as the same state and the press never happens. */
    pState->dwPacketNumber = kb.dwPacketNumber;
}

/* ======================================================================== */
#if defined(_WIN32)
/* ====================  XInput backend  ================================== */
/* ======================================================================== */

#include <xinput.h>
#pragma comment(lib, "xinput.lib")

static BOOL  g_controller_connected[XBOX_MAX_CONTROLLERS] = { FALSE };
static DWORD g_last_packet[XBOX_MAX_CONTROLLERS] = { 0 };

/* The keyboard on port 0 (RECOMP_KEYBOARD=1) comes from keyboard.c, shared
 * with the SDL backend; the GDI window in fb_present.c records the keys. */

void xbox_InputInit(void)
{
    for (DWORD i = 0; i < XBOX_MAX_CONTROLLERS; i++) {
        XINPUT_STATE state;
        DWORD result = XInputGetState(i, &state);
        g_controller_connected[i] = (result == ERROR_SUCCESS);
    }
}

DWORD xbox_InputGetState(DWORD dwPort, XBOX_INPUT_STATE *pState)
{
    XINPUT_STATE xi_state;
    DWORD result;

    if (dwPort >= XBOX_MAX_CONTROLLERS || !pState)
        return ERROR_DEVICE_NOT_CONNECTED;

    result = XInputGetState(dwPort, &xi_state);
    if (result != ERROR_SUCCESS) {
        g_controller_connected[dwPort] = FALSE;
        if (dwPort == 0) {
            /* Keyboard and mouse stand in for an absent pad, so the game is
             * playable with no controller plugged in. */
            int kb;
            memset(pState, 0, sizeof *pState);
            kb = xbox_InputKeyboardPoll(pState);
            if (mkb_merge(dwPort, pState))
                g_controller_connected[dwPort] = TRUE;
            if (kb || mkb_enabled())
                return ERROR_SUCCESS;
        }
        return result;
    }

    g_controller_connected[dwPort] = TRUE;
    g_last_packet[dwPort] = xi_state.dwPacketNumber;

    memset(pState, 0, sizeof(XBOX_INPUT_STATE));
    pState->dwPacketNumber = xi_state.dwPacketNumber;
    pState->Gamepad.wButtons = xi_state.Gamepad.wButtons & 0x00FF;

    pState->Gamepad.bAnalogButtons[XBOX_BUTTON_A] =
        (xi_state.Gamepad.wButtons & XINPUT_GAMEPAD_A) ? 255 : 0;
    pState->Gamepad.bAnalogButtons[XBOX_BUTTON_B] =
        (xi_state.Gamepad.wButtons & XINPUT_GAMEPAD_B) ? 255 : 0;
    pState->Gamepad.bAnalogButtons[XBOX_BUTTON_X] =
        (xi_state.Gamepad.wButtons & XINPUT_GAMEPAD_X) ? 255 : 0;
    pState->Gamepad.bAnalogButtons[XBOX_BUTTON_Y] =
        (xi_state.Gamepad.wButtons & XINPUT_GAMEPAD_Y) ? 255 : 0;
    pState->Gamepad.bAnalogButtons[XBOX_BUTTON_BLACK] =
        (xi_state.Gamepad.wButtons & XINPUT_GAMEPAD_LEFT_SHOULDER) ? 255 : 0;
    pState->Gamepad.bAnalogButtons[XBOX_BUTTON_WHITE] =
        (xi_state.Gamepad.wButtons & XINPUT_GAMEPAD_RIGHT_SHOULDER) ? 255 : 0;
    pState->Gamepad.bAnalogButtons[XBOX_BUTTON_LTRIGGER] = xi_state.Gamepad.bLeftTrigger;
    pState->Gamepad.bAnalogButtons[XBOX_BUTTON_RTRIGGER] = xi_state.Gamepad.bRightTrigger;

    pState->Gamepad.sThumbLX = xi_state.Gamepad.sThumbLX;
    pState->Gamepad.sThumbLY = xi_state.Gamepad.sThumbLY;
    pState->Gamepad.sThumbRX = xi_state.Gamepad.sThumbRX;
    pState->Gamepad.sThumbRY = xi_state.Gamepad.sThumbRY;

    if (dwPort == 0)
        keyboard_merge(pState);

    /* Mouse+keyboard merges on top of a real pad too: the mouse owns the
     * aim stick while it is moving, WASD owns movement while held. */
    if (dwPort == 0)
        mkb_merge(dwPort, pState);

    return ERROR_SUCCESS;
}

DWORD xbox_InputSetState(DWORD dwPort, const XBOX_VIBRATION *pVibration)
{
    XINPUT_VIBRATION xi_vib;

    if (dwPort >= XBOX_MAX_CONTROLLERS || !pVibration)
        return ERROR_DEVICE_NOT_CONNECTED;

    xi_vib.wLeftMotorSpeed = pVibration->wLeftMotorSpeed;
    xi_vib.wRightMotorSpeed = pVibration->wRightMotorSpeed;
    return XInputSetState(dwPort, &xi_vib);
}

BOOL xbox_InputIsConnected(DWORD dwPort)
{
    if (dwPort >= XBOX_MAX_CONTROLLERS) return FALSE;
    return g_controller_connected[dwPort];
}

DWORD xbox_InputGetCapabilities(DWORD dwPort, DWORD dwFlags, XBOX_INPUT_CAPABILITIES *pCaps)
{
    XINPUT_CAPABILITIES xi_caps;
    DWORD result;

    if (dwPort >= XBOX_MAX_CONTROLLERS || !pCaps)
        return ERROR_DEVICE_NOT_CONNECTED;

    result = XInputGetCapabilities(dwPort, dwFlags, &xi_caps);
    if (result != ERROR_SUCCESS) return result;

    memset(pCaps, 0, sizeof(XBOX_INPUT_CAPABILITIES));
    pCaps->Type = xi_caps.Type;
    pCaps->SubType = xi_caps.SubType;
    pCaps->Flags = xi_caps.Flags;
    return ERROR_SUCCESS;
}

/* ======================================================================== */
#else /* !_WIN32 */
/* ====================  SDL2 GameController backend  ===================== */
/* ======================================================================== */

#include <SDL.h>
#include "input_map.h"
#include <stdio.h>

static SDL_GameController *g_pads[XBOX_MAX_CONTROLLERS];
static BOOL  g_controller_connected[XBOX_MAX_CONTROLLERS];
static DWORD g_packet[XBOX_MAX_CONTROLLERS];

/* Set while the framebuffer window's main thread pumps SDL events
 * (src/video/fb_present_sdl.c). The pump already updates the controllers,
 * and SDL_GameControllerUpdate pumps events itself, which on macOS must only
 * happen on the main thread; so then this side only reads them. */
static SDL_atomic_t g_main_pump;

void xbox_InputSetMainPump(int on)
{
    SDL_AtomicSet(&g_main_pump, on);
}

static void update_controllers(void)
{
    if (!SDL_AtomicGet(&g_main_pump))
        SDL_GameControllerUpdate();
}

static int controller_is_open_locked(SDL_JoystickID instance_id)
{
    for (int slot = 0; slot < XBOX_MAX_CONTROLLERS; slot++) {
        if (g_pads[slot]) {
            SDL_Joystick *joystick = SDL_GameControllerGetJoystick(g_pads[slot]);
            if (joystick && SDL_JoystickInstanceID(joystick) == instance_id)
                return 1;
        }
    }
    return 0;
}

static void refresh_controllers_locked(void)
{
    int count;

    for (int slot = 0; slot < XBOX_MAX_CONTROLLERS; slot++) {
        if (g_pads[slot] && !SDL_GameControllerGetAttached(g_pads[slot])) {
            SDL_GameControllerClose(g_pads[slot]);
            g_pads[slot] = NULL;
            g_controller_connected[slot] = FALSE;
        }
    }

    count = SDL_NumJoysticks();
    for (int i = 0; i < count; i++) {
        SDL_GameController *controller;
        SDL_JoystickID instance_id;
        int slot;

        if (!SDL_IsGameController(i))
            continue;
        instance_id = SDL_JoystickGetDeviceInstanceID(i);
        if (instance_id < 0 || controller_is_open_locked(instance_id))
            continue;
        for (slot = 0; slot < XBOX_MAX_CONTROLLERS; slot++)
            if (!g_pads[slot])
                break;
        if (slot == XBOX_MAX_CONTROLLERS)
            break;
        controller = SDL_GameControllerOpen(i);
        if (controller) {
            g_pads[slot] = controller;
            g_controller_connected[slot] = TRUE;
        }
    }
}

static SDL_GameController *controller_for_port_locked(DWORD port)
{
    SDL_GameController *controller = g_pads[port];

    if (!controller || !SDL_GameControllerGetAttached(controller)) {
        refresh_controllers_locked();
        controller = g_pads[port];
    }
    g_controller_connected[port] =
        controller && SDL_GameControllerGetAttached(controller);
    return g_controller_connected[port] ? controller : NULL;
}

/* Whether any controller is open: SDL must stay up for it at shutdown. */
int xbox_InputAnyOpen(void)
{
    int any = 0;

    update_controllers();
    SDL_LockJoysticks();
    for (int i = 0; i < XBOX_MAX_CONTROLLERS; i++) {
        if (g_pads[i] && !SDL_GameControllerGetAttached(g_pads[i])) {
            SDL_GameControllerClose(g_pads[i]);
            g_pads[i] = NULL;
            g_controller_connected[i] = FALSE;
        }
        any |= g_pads[i] != NULL;
    }
    SDL_UnlockJoysticks();
    return any;
}

void xbox_InputInit(void)
{
    /* Keep the default SIGINT/SIGTERM: SDL would turn them into an SDL_QUIT
     * that nothing reads without a window, and Ctrl-C would stop working. */
    SDL_SetHint(SDL_HINT_NO_SIGNAL_HANDLERS, "1");
    if (!SDL_WasInit(SDL_INIT_GAMECONTROLLER))
        SDL_InitSubSystem(SDL_INIT_GAMECONTROLLER);
    SDL_LockJoysticks();
    refresh_controllers_locked();
    SDL_UnlockJoysticks();
}

/* RECOMP_PADMAP_FILE=<path>: remappable controller controls. Lines:
 *   CONTROL=source        (16 pad controls, source names as in
 *                          xbox_InputMap_SourceName: south, east, ...,
 *                          left_trigger, dpad_up, ...)
 *   left_stick=left|right|none, right_stick=...
 *   deadzone_left=N, deadzone_right=N, trigger_threshold=N,
 *   button_threshold=N   (percent)
 * Unlisted controls keep the identity defaults. Loaded once. */
static const InputPadMap *padmap_load(void)
{
    static InputPadMap map;
    static int loaded = -1;
    const char *path;
    FILE *f;
    char line[256];

    if (loaded >= 0)
        return &map;
    loaded = 1;
    xbox_InputMap_PadMapDefaults(&map);
    path = getenv("RECOMP_PADMAP_FILE");
    if (!path || !*path)
        return &map;
    f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "  [INPUT] padmap file %s not found; using defaults\n", path);
        return &map;
    }
    while (fgets(line, sizeof line, f)) {
        char *eq = strchr(line, '=');
        char *nl;
        int c, src;
        if (!eq || line[0] == '#' || line[0] == '\n')
            continue;
        *eq = 0;
        nl = strchr(eq + 1, '\n');
        if (nl) *nl = 0;
        {
            char *t = eq - 1;
            while (t >= line && (*t == ' ' || *t == '\t')) *t-- = 0;
        }
        c = xbox_InputMap_ControlFromName(line);
        if (c >= 0 && c < INPUT_PAD_CONTROL_COUNT) {
            src = xbox_InputMap_SourceFromName(eq + 1);
            if (src < 0)
                fprintf(stderr, "  [INPUT] padmap: unknown source '%s' for %s\n", eq + 1, line);
            else
                map.source[c] = (uint8_t)src;
        } else if (!strcmp(line, "left_stick") || !strcmp(line, "right_stick")) {
            int v = !strcmp(eq + 1, "left") ? INPUT_STICK_LEFT
                  : !strcmp(eq + 1, "right") ? INPUT_STICK_RIGHT
                  : !strcmp(eq + 1, "none") ? INPUT_STICK_NONE : -1;
            if (v >= 0) {
                if (line[0] == 'l') map.left_stick = (uint8_t)v;
                else                map.right_stick = (uint8_t)v;
            }
        } else if (!strcmp(line, "deadzone_left"))       map.deadzone_left = (uint8_t)atoi(eq + 1);
        else if (!strcmp(line, "deadzone_right"))      map.deadzone_right = (uint8_t)atoi(eq + 1);
        else if (!strcmp(line, "trigger_threshold"))  map.trigger_threshold = (uint8_t)atoi(eq + 1);
        else if (!strcmp(line, "button_threshold"))   map.button_threshold = (uint8_t)atoi(eq + 1);
        else
            fprintf(stderr, "  [INPUT] padmap: unknown key '%s'\n", line);
    }
    fclose(f);
    fprintf(stderr, "  [INPUT] padmap loaded from %s\n", path);
    return &map;
}

/* SDL controller -> InputRaw (sources 0..32767, buttons 0 or 32767). */
static void pad_raw_from_sdl(SDL_GameController *c, InputRaw *raw)
{
    static const struct { int btn; int src; } btnmap[] = {
        { SDL_CONTROLLER_BUTTON_A, INPUT_SRC_SOUTH },
        { SDL_CONTROLLER_BUTTON_B, INPUT_SRC_EAST },
        { SDL_CONTROLLER_BUTTON_X, INPUT_SRC_WEST },
        { SDL_CONTROLLER_BUTTON_Y, INPUT_SRC_NORTH },
        { SDL_CONTROLLER_BUTTON_BACK, INPUT_SRC_BACK },
        { SDL_CONTROLLER_BUTTON_GUIDE, INPUT_SRC_GUIDE },
        { SDL_CONTROLLER_BUTTON_START, INPUT_SRC_START },
        { SDL_CONTROLLER_BUTTON_LEFTSTICK, INPUT_SRC_LEFT_STICK_CLICK },
        { SDL_CONTROLLER_BUTTON_RIGHTSTICK, INPUT_SRC_RIGHT_STICK_CLICK },
        { SDL_CONTROLLER_BUTTON_LEFTSHOULDER, INPUT_SRC_LEFT_SHOULDER },
        { SDL_CONTROLLER_BUTTON_RIGHTSHOULDER, INPUT_SRC_RIGHT_SHOULDER },
        { SDL_CONTROLLER_BUTTON_DPAD_UP, INPUT_SRC_DPAD_UP },
        { SDL_CONTROLLER_BUTTON_DPAD_DOWN, INPUT_SRC_DPAD_DOWN },
        { SDL_CONTROLLER_BUTTON_DPAD_LEFT, INPUT_SRC_DPAD_LEFT },
        { SDL_CONTROLLER_BUTTON_DPAD_RIGHT, INPUT_SRC_DPAD_RIGHT },
    };
    size_t i;
    memset(raw, 0, sizeof *raw);
    for (i = 0; i < sizeof btnmap / sizeof btnmap[0]; i++)
        if (SDL_GameControllerGetButton(c, btnmap[i].btn))
            raw->src[btnmap[i].src] = 32767;
    raw->src[INPUT_SRC_LEFT_TRIGGER] =
        (int16_t)SDL_GameControllerGetAxis(c, SDL_CONTROLLER_AXIS_TRIGGERLEFT);
    raw->src[INPUT_SRC_RIGHT_TRIGGER] =
        (int16_t)SDL_GameControllerGetAxis(c, SDL_CONTROLLER_AXIS_TRIGGERRIGHT);
    raw->lx = SDL_GameControllerGetAxis(c, SDL_CONTROLLER_AXIS_LEFTX);
    raw->ly = (int16_t)(-1 - SDL_GameControllerGetAxis(c, SDL_CONTROLLER_AXIS_LEFTY));
    raw->rx = SDL_GameControllerGetAxis(c, SDL_CONTROLLER_AXIS_RIGHTX);
    raw->ry = (int16_t)(-1 - SDL_GameControllerGetAxis(c, SDL_CONTROLLER_AXIS_RIGHTY));
    /* Directional stick sources, for bindings that use them. */
    raw->src[INPUT_SRC_LSTICK_UP]    = raw->ly > 0 ? raw->ly : 0;
    raw->src[INPUT_SRC_LSTICK_DOWN]  = raw->ly < 0 ? -raw->ly : 0;
    raw->src[INPUT_SRC_LSTICK_LEFT]  = raw->lx < 0 ? -raw->lx : 0;
    raw->src[INPUT_SRC_LSTICK_RIGHT] = raw->lx > 0 ? raw->lx : 0;
    raw->src[INPUT_SRC_RSTICK_UP]    = raw->ry > 0 ? raw->ry : 0;
    raw->src[INPUT_SRC_RSTICK_DOWN]  = raw->ry < 0 ? -raw->ry : 0;
    raw->src[INPUT_SRC_RSTICK_LEFT]  = raw->rx < 0 ? -raw->rx : 0;
    raw->src[INPUT_SRC_RSTICK_RIGHT] = raw->rx > 0 ? raw->rx : 0;
}

DWORD xbox_InputGetState(DWORD dwPort, XBOX_INPUT_STATE *pState)
{
    /* The guest polls input every frame: a reliable park point for
     * the guest main thread during snapshots. */
    xbox_EmuParkPoint();
    if (dwPort >= XBOX_MAX_CONTROLLERS || !pState)
        return ERROR_DEVICE_NOT_CONNECTED;

    update_controllers();
    SDL_LockJoysticks();
    SDL_GameController *c = controller_for_port_locked(dwPort);
    if (!c) {
        SDL_UnlockJoysticks();
        if (dwPort == 0 && xbox_InputKeyboardPoll(pState))
            return ERROR_SUCCESS;
        return ERROR_DEVICE_NOT_CONNECTED;
    }

    memset(pState, 0, sizeof(XBOX_INPUT_STATE));
    pState->dwPacketNumber = ++g_packet[dwPort];
    {
        InputRaw raw;
        pad_raw_from_sdl(c, &raw);
        xbox_InputMap_PadMap(padmap_load(), &raw, &pState->Gamepad);
    }
    SDL_UnlockJoysticks();

    if (dwPort == 0)
        keyboard_merge(pState);
    return ERROR_SUCCESS;
}

DWORD xbox_InputSetState(DWORD dwPort, const XBOX_VIBRATION *pVibration)
{
    if (dwPort >= XBOX_MAX_CONTROLLERS || !pVibration)
        return ERROR_DEVICE_NOT_CONNECTED;

    update_controllers();
    SDL_LockJoysticks();
    SDL_GameController *c = controller_for_port_locked(dwPort);
    if (!c) {
        SDL_UnlockJoysticks();
        return ERROR_DEVICE_NOT_CONNECTED;
    }

    /* SDL rumble needs a duration; refresh for ~1s on each call (the game
     * polls vibration continuously). */
    SDL_GameControllerRumble(c, pVibration->wLeftMotorSpeed,
                             pVibration->wRightMotorSpeed, 1000);
    SDL_UnlockJoysticks();
    return ERROR_SUCCESS;
}

BOOL xbox_InputIsConnected(DWORD dwPort)
{
    BOOL connected;

    if (dwPort >= XBOX_MAX_CONTROLLERS)
        return FALSE;
    update_controllers();
    SDL_LockJoysticks();
    connected = controller_for_port_locked(dwPort) != NULL;
    SDL_UnlockJoysticks();
    return connected;
}

DWORD xbox_InputGetCapabilities(DWORD dwPort, DWORD dwFlags, XBOX_INPUT_CAPABILITIES *pCaps)
{
    (void)dwFlags;
    if (dwPort >= XBOX_MAX_CONTROLLERS || !pCaps)
        return ERROR_DEVICE_NOT_CONNECTED;

    update_controllers();
    SDL_LockJoysticks();
    if (!controller_for_port_locked(dwPort)) {
        SDL_UnlockJoysticks();
        return ERROR_DEVICE_NOT_CONNECTED;
    }

    memset(pCaps, 0, sizeof(XBOX_INPUT_CAPABILITIES));
    pCaps->Type    = 1;   /* XINPUT_DEVTYPE_GAMEPAD */
    pCaps->SubType = 1;   /* XINPUT_DEVSUBTYPE_GAMEPAD */
    pCaps->Flags   = 0;
    SDL_UnlockJoysticks();
    return ERROR_SUCCESS;
}

#endif /* _WIN32 */
