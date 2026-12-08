# VizInspect — CAD-guided industrial assembly inspection

## Live Demo

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cadvision-inspector.streamlit.app)

Try the interactive application:
https://cadvision-inspector.streamlit.app

## Problem statement 1
Detect present and absent components in the supplied real images and visualize their expected CAD regions. This implementation uses the supplied CAD render (FG_00.png), red-channel stencil mask, JSON mapping and complete-looking real photo (BG_00.png) as an additional reference. No trained model or GPU is needed. The reference is assumed to be a correctly assembled baseline, not independently certified.

## Run on Windows
1. Extract the project ZIP and open its folder in VS Code.
2. Create a folder named `data` in the project. Copy all seven original company files into it, keeping the filenames unchanged. The source images are not included in this archive.
3. Run these commands in the VS Code terminal:

```powershell
python -m pip install -r requirements.txt
python inspect_parts.py --data data --out results
python -m streamlit run app.py
```

The CLI processes every `BG_00_TestImage*.png`, producing a PNG inspection report for each plus a 96-row CSV and JSON. The optional Streamlit application displays one test at a time and provides download buttons.

## Method
- Read the JSON's `Name` and `StencilValue` fields. OpenCV uses BGR channel order, so index 2 gives the mask's red-channel stencil ID.
- Resize the 4032×3024 mask to 2048×1536 using nearest-neighbor interpolation. Keep the largest connected region for each ID to discard scattered anti-aliased boundary artifacts. Require >=100 connected pixels and width/height >=3. A smaller/hidden region is NOT_VERIFIABLE, not absent. Largest-component filtering is specific to these single-instance IDs and may omit genuinely disconnected visible portions.
- The provided CAD render, baseline photo and test photos share a closely matched view. Directly transfer the CAD masks; no SIFT or homography is applied to these already aligned images. Reject gross global changes (>15% of pixels changing by >20 levels). This is a coarse safeguard, not a registration quality guarantee.
- Within each eroded component mask, calculate fraction of pixels whose maximum BGR-channel absolute difference exceeds 20 intensity levels. Also calculate the test/reference mean Sobel gradient magnitude ratio (texture retention).
- If change fraction <0.20: PRESENT (consistent with the baseline). Otherwise search locally using high-pass masked normalized cross-correlation over translations ±25 px and rotations in 15° steps. Score >=0.55: PRESENT_CHANGED. If change >=0.40 and texture ratio <0.25, with no convincing match: ABSENT. If change >=0.45, texture ratio <0.65 and match <0.35: SUSPECTED_ABSENT. Other changed regions: REVIEW. These are heuristic thresholds tuned on these samples, not calibrated probabilities. The rotational match is a visual hint, not a measured mechanical angle.
- Color CAD and real masks green (present), amber (changed/review), red (absent/suspected absent); changed regions on the real side use the estimated local transform. Absent overlays are expected positions, not observed objects. Gray/unverifiable parts are listed in the CSV rather than drawn as misleading marks.

## Observed results (actual supplied images)
| Test image | Present unchanged | Present changed | Absent | Suspected absent | Not verifiable |
|---|---:|---:|---:|---:|---:|
| BG_00_TestImage.png | 12 | 0 | 2 | 0 | 18 |
| BG_00_TestImage2.png | 12 | 2 | 0 | 0 | 18 |
| BG_00_TestImage3.png | 13 | 0 | 0 | 1 | 18 |

Test 1: IDs 10 (`large_washer_1`) and 24 (`hex nut style 1 gradeab_iso-7_BRep_1.021`) are classified absent at the upper right. Test 2: the same IDs are present but changed. Test 3: ID 25 (`hex nut style 1 gradeab_iso-7_BRep_1.017`) is suspected absent/damaged/occluded; washer ID 7 remains present. This last result is not a confirmed physical absence. The test photos appear to include edited regions rather than independently captured physical defects.

## Limitations and validation
Only the seven supplied files were tested. The separate TestCase2 folder has not been supplied or evaluated. A single view cannot verify occluded parts. The method is reference-assisted, not CAD-only, and assumes the baseline has the expected visible parts. It is sensitive to large viewpoint/lighting changes and the small search window cannot find parts relocated far away. No ground-truth labels or independent test set were provided, so no accuracy percentage is claimed. A production system should use calibrated camera registration, multiview observations, instance segmentation and independent validation. See ARCHITECTURE.md for Problem Statement 2.
