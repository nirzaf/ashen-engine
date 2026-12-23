# Ashen improvement checklist

For an engine improvement pass, choose the first open item in scope or a documented limit the user wants to improve. Use the shot beside it to expose the problem. Inspect the actual render and record what changed, how it was checked and what still needs work. Keep reusable source scenes. Delete temporary media and review revisions created for the check. A checkmark covers only the behavior described beside it.

## Verified in the Mac engine

- [x] **120 fps delivery.** Decoded a one-second 3840 × 2160 Film export with 120 distinct H.264 frames, evenly spaced timestamps and one second of stereo audio. The M5 Max took 13.7 seconds for the moving lake camera with four subframes. Checked Bridge frames 0, 572 and 959 at 120 fps.
- [x] **Footing and weight transfer.** Compared a planted sole at 0.16 and 0.33 seconds of a walk and reviewed an 86-frame run at 60 fps. Check heel roll, toe-off and the airborne interval when changing gait.
- [x] **Body controls.** Reviewed three builds with different proportions. Waist, shoulder width, hip width, muscle and leg length adjust the same rig.
- [x] **Expression and grip.** Reviewed eyelids, cheek motion during a smile and hand curling. The portrait and hands are still stylized.
- [x] **Directed movement.** In `arrival`, walk 1.5 m, stop, turn 90°, sit on a 45 cm bench, pause and stand. The route finishes at 6.3 s. Reviewed frames from the 390-frame 640×360 export at 60 fps.
- [x] **Stairs and ramps.** Reviewed two steps up and down and a 12° uphill walk from the side. The planted heel, sole and toe stayed fixed between 0.65 and 1.10 s on the first 16 cm step. Corrected a patch of scalp visible in profile.
- [x] **Contact sounds.** Compared the encoded audio of `arrival` with its eight planned footfalls. Each onset was within 1 ms of the cue and there were no extra steps while seated.
- [x] **Hand direction.** Reviewed six close-up poses with `hero.left_hand`. The index finger stays extended as the other fingers curl, then the palm turns and opens. Smoothed the wrist and checked all five fingertip coordinates.
- [x] **Grasp and release.** Reviewed the mug pickup and two-hand carrier on Metal. Each 72-frame movie had 37 full-hold samples per active hand and zero missed anchors. Also inspected a rotated mug and an out-of-reach placement. Corrected the little finger crossing the handle. Finger contact remains an approximation.
- [x] **Seated posture and reach.** Compared three builds from front, profile and three-quarter views. Adjusted shoulder motion, folds at bent elbows and knees, seated hip volume, jacket clearance and hands resting on thighs. Checked the transition in `arrival`. Loose cloth and body collision are still open.
- [x] **Fast motion.** Compared a blended 32-sample shutter with 32 separate poses at 1280 × 720. The frame took 30 ms instead of 232 ms on the M5 Max, with a mean difference of 0.1 of 255 levels. Bars turning at 30 and 300 degrees a second blend. At 3,000 they take a pose per sample and match exactly.
- [x] **Fast motion through a lens.** Rendered the 360-frame [Standard](examples/standard.py) at 1080p60 with a 20 mm aperture and 24 samples in 15.5 seconds on the M5 Max, down from 47. A 24-sample frame of [Escapement](examples/escapement.py) differed from separate poses by 0.7 of 255 levels, about as much as going from 12 to 24 samples.
- [x] **Large custom shaders.** Compiled hooks once per tag. Compared 27 frames from every example against the previous engine: scenes without hooks matched exactly and the rest stayed within one level of 255. Sky and `POST` still compile as one piece.
- [x] **Lamps.** Lit a workshop with nine bulbs and tubes, traced shadows and one bounce. At 1920 × 1080 with 25 samples a still took 8.6 s on a busy M5 Max. Nine samples took 7.7 s, down from 17.8 before each sample drew one lamp and unlit surfaces stopped tracing. The mean difference between the two was 2 to 3 of 255 levels, mostly grain. Very small bright surfaces can still flicker under bounced light, so give bulbs `traced=False`.
- [x] **See-through and unlit surfaces.** Reviewed a figure of 9 million triangles made only of `clear`, `unlit` and `mark` surfaces in that workshop. The `POST` glow follows her outline without a dark edge. Fewer than about 16 samples leave visible grain in the clear parts.
- [x] **Older shots.** Drew 27 stills of the shipped examples with the engine before and after lamps. 25 matched, the largest difference among them one level. Two with an area light and 16 samples moved by up to 8 and 34 levels at shadow edges, 0.03 and 0.10 on average.
- [x] **Older shots, again.** Drew the same 27 stills after figures from pictures went in. All drew, and the largest differences were again in the two area-light shots with 16 samples.
- [x] **Cloth.** Reviewed a six-second export of [Standard](examples/standard.py) with a gust at 2.2 s. The panel folds, lifts and settles. Cloth can pass through itself.

## People and physical interaction

- [x] **Balance and uneven terrain.** In [Windwalk](MOVEMENT.md) a 13 kg load crossed a terrain tile. The planted left sole stayed at (1.42603, 0.69038, 0.08969) m at 0.62 and 0.94 s. The push response reached 3.54 cm at 1.25 s and returned to zero with both feet supporting the turn exit. Balance uses estimated body masses and a directed path.
- [x] **Portrait realism.** Compared two seeds under a moving soft light and hard backlight. Inspected eyelids, tear lines, catchlights, cheek detail, hair roots and lip edges. Geometry, texture and hairlines remain stylized.
- [x] **Speech and expression.** Reviewed and listened to the 72-frame [dialogue](PERFORMANCE.md) export. Checked lip closure at 0.55 s, open jaw at 0.99 s, teeth and raised tongue around 1.31 s, a pause and an asymmetric smile. Voice and mouth keys share time but need manual alignment.
- [x] **Hair and cloth.** Reviewed the 134-frame Windwalk turn. Fixed trousers breaking through the coat and compared six matching poses. Turn lag fell from 21.5° at 2.63 s to zero at 3.78 s. Local clearances can still fail on extreme poses.
- [x] **Solid objects.** Dropped the 180 g [key](DYNAMICS.md) onto wood at 60 fps. Four contacts lost momentum, friction stopped the slide at 0.8264 s and velocity was zero at 1 s. Decoded first impact at 0.308104 s against 0.308008 s planned. Fixed orientation on a flat box.

- [x] **Figures from pictures.** [Brought in](PICTURES.md) a drawn fox, a drawn pony and a painted woman in front of a cluttered workshop. Their outlines matched the pictures by 96%. The fox and pony walked, waved, hopped and danced without tearing, and a seven-second film of both at 1080p30 took 31 s on the M5 Max. Hidden sides carry plain color only. An arm that holds something across the chest still pulls at the clothes behind it.

## Picture and world

- [x] **Environment.** Checked [Shallows](examples/shallows.json) on a board and a close-up at 0.60 s. Reviewed foot spray, wet shoes, expanding ripples, bending reeds and airborne particles. Softened the plume. Wind also drives the hair in Windwalk. Water and smoke are visual approximations.
- [x] **Materials.** Rotated the [bottle](examples/glass.json) against a window. Compared traced absorption and a 2 mm thickness limit. Checked the refracted frame, base and brushed cap. See [limits of the glass model](OPTICS.md).
- [x] **Light.** Moved a disk light across the face and polished bottle under ray lighting. Reviewed eye glints, contact shadows, bounced fill and shifting specular reflections. Raster uses directional shadow maps.
- [x] **Camera.** Reviewed a 58-frame [push-in and reverse](DIRECTING.md) with easing, focus tracks, breathing, a 6 mm aperture and 180° shutter. Frames 28 and 29 changed angle cleanly without blending the two views.
- [x] **Fine detail in motion.** Compared 4K Cinema and Film ring and wire crops with adjacent decoded H.264 frames. Reviewed cloud motion and a nine-frame star pan. Filtering preserves thin bright curves in the sampled frames. Compression still softens faint stars.
- [x] **Color and delivery.** Decoded one-second [Daybreak](examples/daybreak.json) exports with 60 frames each at 3840 × 2160. Checked BT.709 H.264 and 10-bit BT.2020 PQ HEVC, dark and bright frame levels, the gradient and cut. Both 48 kHz stereo AAC tracks started the chime at 0.500125 s. HDR display calibration remains unverified.

## Sound, editing and agent workflow

- [x] **Sound.** Listened to the [rug crossing](examples/foley.request.json) with a studio response and music dipping under speech. Confirmed two stone and two carpet steps and a generated peak of 0.80245 before encoding. Speech uses the Mac's installed voice.
- [x] **Continuity.** The [reverse angle](examples/reverse.json) kept the same character, mug and timeline with zero grip misses in 60 held samples. Changed just the second view from 28° to 32° and compared saved scene revisions.
- [x] **Speed.** Two 640 × 360 Film takes of Daybreak on M5 Max at 24 fps with two shutter samples per frame gave identical decoded frame hashes. Geometry reuse reduced packing from 48 times to once with 47 reuses. After meshes moved to the GPU, the same pair still matched and took 0.216 s and 0.205 s. This comparison covers one static set with a moving camera.
- [x] **GPU geometry.** Compared 47 frames from 24 raster, reflection, GI and HDR cases at 960 × 540 with the previous renderer. In the frame that changed most, a Halo reflection frame, 0.055% of pixels differed by more than four levels. Confirmed that meshes edited in place redraw correctly and that memory stays level over 240 moving ray-traced poses.
- [x] **Agent experience.** From an extracted Mac package, directed a rotating tinted bottle with a gold cap. Used the existing Python environment and native build. Discovered `transmission`, corrected an out-of-range value using the error path, rendered 48 frames from one JSON request and changed only the tint by revision ID. Confirmed the same material range and view tracks through MCP and inspected the reverse shot at 1.2 s.

See [Features](FEATURES.md) for available capabilities and [Characters](CHARACTERS.md) for placement and rig limits.
