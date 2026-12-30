# Validator modifications

What this fork changes in idtracker.ai's Validator, and why. For anyone
validating trajectories with it, and for anyone re-applying these changes after
a merge from upstream.

**Nothing about tracking changes here.** Segmentation, crossing detection,
fragmentation, identification and gap closing are untouched by everything on
this page. These are changes to the tool you use *after* tracking, to correct
its output by hand — plus the small pieces of `Blob`, `ListOfBlobs` and
`Session` that tool drives.

The starting point is that validating a long recording is hours of manual,
unrepeatable work, and the upstream Validator has no undo, saves only when
asked, and loses everything if a save fails. Most of what follows is about
that.

## At a glance

| | What it does |
|---|---|
| **Ctrl+Z** | Undoes the last edit. Twenty deep, in memory, gone when you close the Validator. |
| **Swap with…** | Exchanges two identities along a fragment, instead of renaming one. |
| **Extend…** | Repeats the clicked centroid over the next N frames. |
| **Merge with…** | Leaves one point on an animal that has two, or that segmentation cut in two. |
| **2 points** | Lists every animal with two points; merges the safe ones together, with one undo. |
| **Next with unlabelled animal** | Goes to a gap where one animal without ID can only be the missing one; **Give it this ID** names it. |
| **Autosave** | Saves by itself every five minutes, with no dialogs. |
| **Backup on failure** | A save that fails writes to `~/idtrackerai_backups/` instead of losing the work. |
| **Drive that disconnects** | Noticed within 5 seconds: the work is saved at home at once, and in the session when the drive is back. |
| **Set Presence Interval** | Right-click an identity's colour. Frames outside the interval stop counting as "Miss id" errors. |
| **Min duration** | Hides errors shorter than N frames. |
| **Filter pair** | Shows only errors belonging to two chosen identities. |
| **N** | Selects the next error in the list. |
| **Flag unambiguous** | Ticks every "Miss id" gap that no other animal comes near (the **Vicinity** distance). |
| **Interpolate all flagged** | Fills every ticked gap with a straight line, as one Ctrl+Z step. |
| **I** | Starts interpolating the selected error, or the selected identity. |
| **PCHIP** | An interpolation mode that cannot overshoot between fixed points. |
| **Hold A / D / ← / →** | Scrubs through frames instead of stepping once. |
| **Video Info tab** | Frame rate, resolution, frame count, animal count, video files. |

## Saving

**A failed save used to look like a successful one.** `SaveSessionObjects` runs
on a worker thread and let any exception escape, where Qt logged it and nothing
else happened: the progress dialog closed, the Validator carried on, and
nothing had been written. Session folders live on network drives and synced
folders that disconnect without warning, so this is not hypothetical.

The save is now wrapped. If it fails, the session and the blobs are written to
`~/idtrackerai_backups/<session folder>_<when it was tracked>_<code>/` instead, and you are told what failed
and where the work went. If the backup fails too you are told that as well,
and told not to close the Validator, because the work is still in memory.

**When the drive goes away**, which external drives do for a moment, the
Validator notices within 5 seconds, says so in its title, and saves the work in
the home folder. It saves it in the session as soon as the drive is back. After
every save of a session on another drive a copy is also kept in
the same place. The code comes from the path without the drive letter, so a
session copied to another folder has its own. If that copy
has corrections that never reached the session, they are offered when the
session is opened; a copy that is not wanted is renamed, not deleted. `session.json`, the blobs and the trajectories are written
with another name and moved into place, so a drop in the middle of a save leaves
the previous files whole. Closing or changing session waits for the trajectory
files, and stays open if they could not be written.

To resume from a backup by hand, copy `session.json` and `list_of_blobs.pickle` back
into the original session folder once the drive is available again.

**The Validator saves by itself every five minutes.** Autosaves are silent: no
progress dialogs, no focus stolen, no progress bars in the terminal. That is
the whole reason `ListOfBlobs.save` gained a `verbose` argument. An autosave
is skipped while another save is still running, and does nothing when there is
nothing unsaved.

Note that a save — automatic or not — also recomputes and rewrites the
trajectory files. On a long session that is not instant.

## Next session

**Next session [Ctrl+N]**, under the list of errors and in the Session menu,
opens the session that comes next by name in the same folder. Numbers count as
numbers, so `session_trial3` comes before `session_trial15`. Folders without a
`session.json` are skipped. Unsaved changes are asked about first, as when
opening any other session. After the last session it only says so.

A session that cannot be loaded no longer replaces the open one: before, its
folder was already set while the corrections in memory were of the previous one.

## Undo

**Ctrl+Z reverses the last edit.** A propagated identity change that went the
wrong way used to mean reloading the session and losing everything done since
the last save.

Two kinds of snapshot are taken, depending on the edit. Identity edits record
the `user_generated_identities` and `user_generated_centroids` of the blobs
that could be touched — for a propagated edit, that is the whole fragment,
since propagation stops at fragment boundaries. Edits that add or remove blobs
(Merge, Extend, Interpolate) also record the blob lists of the frames involved.

Three things worth knowing:

- **It is in memory and per-session.** Closing the Validator discards the
  stack. It is not a substitute for saving.
- **Twenty edits deep.** Snapshots of a long fragment are not small.
- **Undoing recomputes the whole video.** An edit can have propagated anywhere
  along a fragment and the snapshot does not record how far, so the safe thing
  is to recompute everything. On a long session there is a pause.

## The three new edits

All three are on the dialog that opens when you double-click a blob, next to
the existing **Change id**, **Interpolate**, **Reset** and **Remove**.

### Swap with…

**Exchanges two identities, rather than renaming one.** After a crossing that
the identification network resolved the wrong way round, both animals carry
each other's identity. **Change id** can only rename one of them, which leaves
the other duplicated for the rest of the fragment and turns one error into two.

Swap moves both at once, and propagates along the fragment the way a normal
identity change does — same stack walk, same fragment boundary. A blob that
carries only one of the two identities is renamed rather than skipped, which is
what makes it safe to run along a fragment where only some blobs are crossings.

Swapping the same pair twice puts everything back, so it is its own undo.

### Extend…

**Repeats the clicked centroid over the next N frames.** An animal that stops
moving can stop being segmented — it blends into the background, or settles
against a wall. Interpolating that gap draws a straight line between two points
that are in the same place anyway; stamping the centroid says the same thing in
one step.

It uses the same `ListOfBlobs.add_centroid` as everything else, so a frame that
already has a blob there gets a centroid added to it, and a frame with no blobs
gets a new user-added one.

### Animals with two points

Segmentation can cut one animal in two outlines, and an interpolated ID can end
up next to the point that the outline already had. **2 points** in the list of
errors looks for both. The search takes about 10 seconds, so it only starts when
the button is pressed; afterwards only edited frames are looked at again.

Rows whose **Flag** is already ticked are the safe ones, and **Merge all
flagged** does them all as one undoable edit. A row is safe only if every other
identity is on its own outline, the two pieces together are as big as the same
animal when it is whole (within 25%), and merging leaves no step in the path
longer than 0.35 animal lengths, nor one more than 0.1 longer than before. Everything else is for the user to look at:
**Merge** does the selected row and **Not one animal** hides it. Rows with two
different IDs are never flagged; **Merge** asks which one stays.

In the same way, **Next with unlabelled animal** (with the "Miss id" tools) goes
to the next gap where only that ID is missing and only one animal has none.
Nothing changes until **Give it this ID** is pressed.

### Merge with…

It first offers the outline's own points, when it has several, and the outlines
that touch it, with or without ID. With "Propagate action" it follows them for
as long as they are there and together are no bigger than one animal. If there
is nothing of the kind it asks for the other identity, as described below.

**Rebuilds one blob from two.** Segmentation splits an animal often enough — a
fish whose tail falls below the intensity threshold, one partly behind a
structure — and no amount of identity editing fixes it, because the geometry is
wrong: the tracker sees two objects where there is one.

The merged blob is the convex hull of the combined contours. Everything
downstream (centroid, area, bounding box, orientation) is derived from the
contour, so the merged blob is a normal blob. It is marked `added_by_user`, like
blobs you add by hand, so the Validator's reset path removes it rather than
trying to restore identities it never had.

Sharp edges, because this one is structural rather than an identity edit:

- **It finds blobs by identity, not by object.** The blob you clicked does not
  exist as the same object in later frames; its identity does. Two blobs in a
  frame carrying either of the two identities are the ones merged.
- **A convex hull is not the animal's outline.** For a fish bent into a C, the
  hull spans the gap. Area and orientation of a merged blob are approximations.
- **Propagation is bounded.** There is no fragment to stop at, so it stops when
  the two parts stop being separate, and in any case after
  `MERGE_PROPAGATION_FRAMES` (100) frames. Without a bound it would run to the
  end of the video, merging blobs long after the two parts stopped belonging to
  the same animal.

## The error list

Upstream reports four kinds of error and shows all of them. On a long recording
that is a list nobody can work through. Three filters narrow it, and none of
them changes the data — they are display filters.

### One type of error at a time

The buttons over the list say how many errors of each type there are. Pressing
one lists only that type and shows its tools under the list: first what acts on
all the errors of the type, then what acts on the selected one. **Next [N]**
stays inside the type. With **All**, the tools are those of the selected row.
Changing the type only hides rows, so the flags are kept.

**Filters** opens Min duration, Filter pair, Hide No id rows, Autoselect first
error and Respect tracking intervals. It reads *Filters (on)* while one of the
first three leaves errors out. The counts are of what the filters let through.

### Presence intervals

**Says when each animal is actually in the video.** An animal that enters the
arena at frame 4000, or is netted out before the end, has no trajectory outside
the stretch it was there for, and every one of those frames is reported as a
"Miss id". On a long recording that is thousands of rows hiding the handful
that matter.

Right-click an identity's colour swatch in the **Labels** tab and choose **Set
Presence Interval**, then give a frame range as `start-end`, inclusive at both
ends. "Miss id" errors outside it stop being reported. Nothing else is
affected: duplicates, jumps and unidentified blobs are still flagged, and the
trajectories themselves are untouched.

An identity with no interval set is assumed present throughout, so a session
that never uses this behaves exactly as before.

Intervals are stored per session, in `session.json`, under
`presence_intervals`, keyed by the identity number as a string. They survive
save and reload.

### Min duration and Filter pair

**Min duration** hides errors shorter than N frames. A one-frame gap in an
otherwise clean fragment is rarely worth a correction, and there are usually
many of them.

**Filter pair** shows only errors belonging to two chosen identities. Two
animals that keep swapping with each other are worked on as a pair, and
everything else is noise while that is happening.

One catch: **Filter pair also hides every "No id" error**, because those carry
no identity (internally, `-1`). Turn it off to see them again.

### Next [N]

Selects the next error in the list and jumps to it, wrapping round at the end,
so stepping through the list does not need the mouse.

### Hide No id rows

A checkbox in Filters. No id rows are blobs that have no identity; most of
them need nothing done, and they can be most of the list. Ticked, they are left
out; the other rows are not touched. It is off when the Validator opens.

### Flag unambiguous and Interpolate all flagged

**Closes the "Miss id" gaps that nobody could be confused about, all at once.**
Most of a long list of "Miss id" errors is an animal that vanished for a few
frames with nobody else around, and the correction is the same every time: a
straight line. Confirming that, one error at a time, is the slow part.

Each "Miss id" row has a **Flag** checkbox. **Flag unambiguous** ticks it for
every gap where no other animal comes closer than **Vicinity** (default 50 px)
to the straight line across the gap, in any frame of the gap. Other animals
that have no position in a frame are ignored in that frame. Tick or untick any
box by hand afterwards; the button only ever ticks.

**Interpolate all flagged** then fills every ticked gap with that same line, so
what was judged is what is drawn. It is always linear, whatever mode the
interpolation dialog is set to, and the whole batch is one Ctrl+Z step.

Things to know:

- **The flags are lost when the list is rebuilt**, which happens after the fill,
  and whenever a filter or the jumps threshold changes.
- **A gap needs a position on both sides.** One at the very start or end of the
  video has no line to draw. It is never ticked by the button, and if ticked by
  hand it is skipped, and the summary under the buttons says so.
- **"Unambiguous" only looks at where the other animals are.** It does not know
  about walls, structures or a path a fish could not have swum. Skim the result
  before moving on, and use Ctrl+Z if it is wrong.
- **Recomputing is not instant.** The trajectories are recomputed from the
  first to the last frame of the batch, as with any edit.

### Set jump to miss ID

**Removes the positions of a fish that jumped to an empty spot, until it is
back.** For every "Jump" in the list, it looks at the picture in every frame
from the jump to the last one before the return, within 250 frames. Where there
is no animal, that identity becomes missing. The hole is then an ordinary
"Miss id" gap, which can be flagged and interpolated.

- **A position on an animal is kept**, also when it is the wrong animal: that
  is for you to decide. Without a background to compare with, the whole
  excursion is removed, and the summary says that the picture was not checked.
- **A jump with no clear return is left in the list.** So is a jump after which
  the identity stayed longer than it had been before: nothing says which of the
  two places is wrong.
- **A jump that touches a duplication is left too.** A duplicated identity seems
  to jump between its two positions. Solve the duplication first.
- **New jumps can appear afterwards.** The threshold is an average plus a number
  of standard deviations, and removing the largest jumps lowers both. Press it
  again, or raise the threshold.

### Set duplicates to miss ID

Works on every "Dupl" error longer than the number of frames in the box next to
the button (default 10). Shorter ones stay listed. It looks at the picture in
every frame: when only one of the positions is on an animal, that one is kept.
Otherwise **both** are removed, so for a duplication on two real animals where
one is clearly right, correcting it by hand saves data.

Both buttons act only on the errors that are in the list, so **Min duration**
and **Filter pair** apply, and each click is one Ctrl+Z step.

### Swap? rows, Swap IDs... and Not a swap

**Points at places where two identities may have been exchanged.** A "Swap?" row
means that exchanging the two identities there makes both paths at least twice
as short. The minimum distance is set in **Possible swaps** (default 40 px, 0
turns it off). Nothing is corrected until you look at it and confirm.

**Swap IDs...** exchanges the two identities from the start of the selected row
to an end frame. It proposes the last frame before the same pair seems to swap
back, or the end of the video, and you can change it. Unlike "Swap with...", it
is not limited to one fragment. **Not a swap** takes the row off the list until
the session is opened again.

- **It cannot see every swap.** It only uses positions, so it misses animals
  that were exchanged while on top of each other, or while one of them had no
  position for more than 25 frames. An empty list does not prove there are none.
- **"To the end of the video" is a guess.** The identities can become right
  again at a crossing that leaves no trace. Check a few later frames.
- It is off for more than 30 animals, where comparing all pairs is too slow.

### Ping-pong rows and Set ping-pong to miss ID

**Finds the places where an identity flips back and forth, and blanks the wrong
side.** When the tracking cannot decide where an identity is, it gives it to one
blob, then to another, then back, a few frames each. A "Ping-pong" row is three
or more jumps of one identity, each within 50 frames of the next. Its Start and
Length go from the first jump to the last. A jump is a move faster than the
speed next to "Ping-pong", which starts at half a body length per frame; 0
turns the rows off.

"Set ping-pong to miss ID" works on every Ping-pong row in the list:

- It looks at the picture in **every frame** of the episode and compares it
  with the background. Positions with no animal under them are removed.
- **A position on an animal is never removed.** An identity that flips between
  two real animals stays in the list: the picture cannot say which one it is.
- **Every doubt counts as an animal.** The limits are lower than for the other
  checks (20 grey levels, edges within 1 px), the light is matched over the
  whole picture and again around the position, and an animal that swims beside
  another identity still counts. A faint animal in front of a net is not seen
  in every frame, so a stay is kept whole when the animal is seen in at least
  a quarter of its frames. The price is that some wrong positions stay in the list,
  most of all where a person or a sheet changes the light.
- An episode on a duplicated identity is left alone: solve the duplicate first.
- Without a background nothing is removed.

All of it is one Ctrl+Z step. The summary says how many
positions were removed and how many rows are left.

### The background of the setup

**"Is there an animal here" is answered by comparing the picture with a
background.** The background the tracking used is the median of the video
itself, so an animal that stays in one place for most of the video is part of
it, and the spot looks empty with the animal on it. A background made from
several videos of the same setup does not have that problem.

"Setup background..." makes one: choose videos recorded with the same camera
and arena, not moved in between. It takes the median picture of each video and
then the median of those, and saves it as `tank_background.png` in the session
folder. A file with that name next to the video is used too. Without one, the
video's own background is used, and the summaries say which one it was.

A pixel counts when it is more than 30 grey levels away from the background,
after the overall brightness has been matched, and from every background pixel
within 2 px, so an edge that moved slightly is not a difference. An animal is
there when 5 % of a disk of a quarter body length around the position counts.
Whether animals are darker or lighter than the background is learned from a few
positions of steadily moving identities.

**Limits.** The video is searched frame by frame, which can take minutes on a
slow disk; both buttons show a bar with Cancel. A frame found by searching can
be a frame or two away from the one that was tracked, so a fast animal can be
missed. Anything that is not in the background counts as an animal: a
reflection of a moving animal, a shadow, a hand.

"Flag unambiguous" uses the same check when "Check picture" is ticked: a gap
is flagged only if the picture shows an animal on the straight line across it,
looked at in up to three frames of the gap. Gaps where the line runs over empty
floor are left for you.

## The interpolator

**PCHIP, a mode that cannot overshoot.** A cubic or fifth-order spline through
widely spaced fixed points overshoots between them. For a fish that means an
interpolated path that leaves the tank and comes back, which then has to be
corrected by hand. PCHIP is monotone between consecutive points, so it cannot.
It has no spline order, which is why it sits outside the list of orders rather
than in it.

**The default is now Linear, not Cubic.** Filling a short gap, a straight line
between the two fixed points is the claim the data actually supports. Anything
higher-order is inventing motion between them.

Three changes that each save a keystroke or two per correction, which adds up
over hundreds:

- **Enter applies.** Apply is the dialog's default button. Ctrl+A still works.
- **Applying jumps to the end of the gap**, which is where the next error
  usually is.
- **Left-clicking a fixed point jumps to its frame.** The points are drawn on
  the canvas already; previously reaching one meant reading its frame number
  off the drawing and typing it into the player. Left click did nothing in the
  interpolator before, so nothing is displaced — right click still adds and
  moves centroids.

**Shift+R removes from the gap to here.** The positions next to a gap are often
the wrong ones that made it. With **R** they go one frame per key press; in the
logs of real use, four edits in five were one of those. Go to the last frame to
remove, before or after the gap, and press **Shift+R** or the button under the
video, which says which identity and frames it will remove. The identity is
removed from every frame between the gap and the current frame, the current one
included. It is one edit, so one Ctrl+Z brings it all back. **Remove centroid
[R]** is next to it. Both work only while the interpolator is in use.

**I** starts an interpolation without going through the double-click dialog:
for the error selected in the list if there is one, otherwise for the selected
identity at the current frame.

## Length calibration

**The line follows the cursor.** Placing a calibration meant clicking two
points blind and only seeing the line afterwards, so one that landed off the
mark had to be redone. The second click now confirms what is already on screen.

This is why `Canvas` grew a `move_event` signal and `setMouseTracking(True)`:
Qt only reports mouse moves with a button held unless you ask for the rest.

Two bugs went with it:

- **Deleting a calibration deleted the wrong one.** Removal matched
  calibrations by their text, so two with the same points and distance were
  indistinguishable and deleting either row removed the first. `CustomList` now
  also reports the row index, and the calibrator deletes by row.
- **A reloaded calibration crashed.** `LengthCalibration` is a `slots=True`
  dataclass whose `from_dict` never set `color`, so the slot did not exist on a
  reloaded object and every later read of it — painting the line, and `asdict()`
  on the next save — raised `AttributeError`.

The distance prompt is now a numeric field with a positive minimum rather than
a text field with a retry loop. The distance is a denominator, so zero was a
division by zero waiting to happen.

## Video player and Video Info

**Holding a frame-step key scrubs.** Every auto-repeated key used to be
dropped, so holding A or D stepped one frame and then stopped. Moving through a
video a frame at a time meant tapping a key several hundred times. Auto-repeat
is let through for A, D, ← and → only; the other shortcuts toggle things, and
repeating a toggle is never what you want.

**The Video Info tab** shows frame rate, resolution, frame count, animal count
and the video files the session was built from. Frame rate and resolution
decide whether a jump is impossible or merely fast, and a session assembled
from several files needs its file list checked before any of its frame numbers
mean anything. It is all in `session.json`, but reading that mid-validation
means leaving the Validator.

**A frame that cannot be read is tried again.** When the drive with the video
stalls for a moment, OpenCV's capture stays unusable afterwards, and every
frame was drawn as an error until the session was opened again. Now the video
is opened again and the frame asked for once more; if the jump still fails, the
frame is reached by reading forward from an earlier one. Only then is it an
error.

## Where the code is

| File | What changed |
|---|---|
| `extra_tools/validator/validation_GUI.py` | Undo stack, Swap/Extend/Merge, resilient save, autosave, presence-interval dialog, `I` and Ctrl+Z |
| `extra_tools/validator/widgets/errors_explorer.py` | Min duration, pair filter, `Next [N]`, presence-interval masking, Flag column, Vicinity, Flag unambiguous, Interpolate all flagged, Set jump to miss ID, Set duplicates to miss ID, Swap? rows, Ping-pong rows, Setup background, Check picture |
| `extra_tools/validator/widgets/pingpong.py` | Finding ping-pong episodes and choosing what to blank in them |
| `extra_tools/validator/widgets/picture_check.py` | Comparing the picture with a background: is there an animal at a position |
| `extra_tools/validator/widgets/swaps.py` | New — places where two identities seem exchanged, in plain NumPy |
| `extra_tools/validator/widgets/cleanup.py` | New — which frames a jump away and back covers, in plain NumPy |
| `extra_tools/validator/widgets/gaps.py` | New — the straight line across a gap and the "nobody is near" test, in plain NumPy |
| `extra_tools/validator/widgets/interpolator.py` | PCHIP, Linear default, Enter to apply, click-to-jump, `batch_interpolate` |
| `extra_tools/validator/widgets/length_calibrator.py` | Preview line, delete-by-row, numeric distance prompt |
| `extra_tools/validator/widgets/video_info.py` | New — the Video Info tab |
| `blob.py` | `swap_identity`, `propagate_swap_identity` |
| `extra_tools/validator/widgets/two_points.py` | Finds animals with two points and unlabelled animals; no Qt |
| `extra_tools/validator/safe_files.py` | Whole-or-nothing file copies and the copy in the home folder; no Qt |
| `list_of_blobs.py` | `merge_blobs`, `remove_identity`, `swap_identities`, `save(verbose=…)` |
| `session.py` | `presence_intervals` |
| `GUI_tools/widgets_utils/canvas.py` | `move_event` signal, mouse tracking |
| `GUI_tools/widgets_utils/custom_list.py` | `removedItemIndex` signal |
| `GUI_tools/widgets_utils/id_labels.py` | "Set Presence Interval" context-menu entry |
| `GUI_tools/widgets_utils/video_player.py` | Auto-repeat on the frame-step keys |

All paths are under `src/idtrackerai/`. Each change is a separate commit with
its reasoning in the message; `git log --oneline -- src/idtrackerai/extra_tools/validator`
is the short version.

## Re-applying these after an upstream merge

These changes touch upstream files, so a merge from upstream can conflict with
them. To see exactly what this fork changed in the Validator, diff against the
upstream release the changes were written for:

```bash
git archive <upstream-tag> src/idtrackerai | tar -x -C /tmp/upstream
diff -ruN --strip-trailing-cr --exclude=__pycache__ /tmp/upstream/src/idtrackerai src/idtrackerai
```

The same recipe reconstructs the patch set from any later upstream tag, which is
how these changes were extracted in the first place.

`NOTICE` lists every modified and added file, as GPL-3.0 section 5(a) requires.

## Provenance

These began as hand edits to an installed copy of idtracker.ai 6.0.13 made
while validating fish recordings, kept outside version control. They were
isolated by diffing that copy against a pristine 6.0.13 and brought into the
fork here.

Defects were fixed on the way in rather than carried over: a crash when
swapping on a blob with no fragment, dead code, a `LengthCalibration` load
path that raised, an interpolation mode declared with a spline order it does
not have, and a length-calibration change that had accidentally dropped the
explanatory popup and the filter that keeps incomplete calibrations out of the
saved session.

**Flag unambiguous and Interpolate all flagged came later.** They were in a
second hand-patched copy that the first extraction did not look at, and were
ported separately from it. The gap test is a vectorised rewrite of the original
per-frame loops, and batch interpolation became one undo step. The original also
told the error list that a Jump had been corrected after filling Miss id gaps,
which would have marked a selected Jump as accepted; that is not carried over.

**Most of this is not tested automatically.** There is no `pytest-qt` in this
project, so the GUI cannot be driven by clicks. The logic underneath it — the
identity swap, the merge, the presence-interval masking — was verified
directly; everything above that was checked by hand in the running Validator.
The exception is the flagged-gap tools: `tests/validator_flagged_gaps_test.py`
calls their buttons on a real Validator window without a screen, fills gaps in
real blobs and undoes them.
