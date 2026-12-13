/*
 * Save states and rewind: cooperative pauses + guest-RAM snapshots.
 *
 * Every host thread that runs guest code or touches guest memory
 * registers itself (xbox_EmuRegisterThread) and calls
 * xbox_EmuParkPoint() at its loop top. Requesting a snapshot sets
 * the pause flag; threads park at their next park point, the caller
 * waits for all registered threads to park (bounded, with a
 * warning), copies guest RAM, and releases them.
 *
 * What this does not capture: device-internal state (APU DSP, USB
 * OHCI registers, GPU FBO contents). The title re-renders every
 * frame from RAM, so the picture reconverges immediately; audio
 * may glitch once. Threads that never reach a park point (a guest
 * thread spinning in recompiled code between kernel waits) make
 * the snapshot best-effort after the timeout -- documented, not
 * hidden.
 */
#ifndef XBOX_SAVE_STATE_H
#define XBOX_SAVE_STATE_H

/* Thread lifecycle: call at thread start (and ideally at exit). */
void xbox_EmuRegisterThread(const char *role);
void xbox_EmuUnregisterThread(void);

/* Park while a snapshot is being taken. Cheap no-op when running:
 * one volatile load. Call at loop tops and in wait entries. */
void xbox_EmuParkPoint(void);

/* Save / load a full guest-RAM snapshot to/from a file. Both pause
 * the emulation cooperatively for the copy. Load also drops the GL
 * back end's decoded-texture cache when present. Returns 0 on
 * success, nonzero on failure (message already printed). */
int xbox_SaveStateSave(const char *path);
int xbox_SaveStateLoad(const char *path);

/* Default state file: $RECOMP_SAVESTATE_DIR/state1.bin, else the
 * save dir's savestates/state1.bin (created). */
const char *xbox_SaveStatePath(void);

/* Rewind ring, off unless RECOMP_REWIND=1. xbox_RewindTick is called
 * from the presenter's loop; it captures on RECOMP_REWIND_MS
 * (default 500) intervals into a ring of RECOMP_REWIND_DEPTH
 * (default 12) snapshots. xbox_RewindStepBack restores the newest
 * ring entry older than the live state and drops newer ones, so
 * repeated presses walk backwards. Returns 1 if it restored. */
int xbox_RewindEnabled(void);
void xbox_RewindSetEnabled(int on);
void xbox_RewindTick(void);
int xbox_RewindStepBack(void);

/* 1 while a snapshot pause is in effect (presenter may show it). */
int xbox_EmuPaused(void);

#endif /* XBOX_SAVE_STATE_H */
