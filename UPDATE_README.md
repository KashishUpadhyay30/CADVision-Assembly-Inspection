# VizInspect — two-dataset update

Merge these files into the existing VizInspect_Actual folder. Replace app.py and inspect_parts.py. Keep the original dataset files directly in data/. The included second dataset goes in data/TestCase2/; do not overwrite the first dataset's images.

From the project terminal, stop Streamlit with Ctrl+C and run:

```powershell
python inspect_parts.py --data data/TestCase2 --out results_case2
python -m streamlit run app.py
```

Select data/TestCase2 in the Dataset menu and BG_00.png in the image menu. Run inspection. Download the PNG and CSV. For the first dataset, select data.

## Method and limitations
Case 1: reference-assisted comparison of aligned real images using CAD mask regions, pixel differences, gradient texture and local rotation/translation matching. Case 2: CAD-only, approximately aligned fixed-view geometry. The red-channel mask is resized with nearest-neighbor interpolation; large contiguous regions are examined. Canny edge proximity supports plate/box/side bolt identification. Hough circle radius divided by equivalent expected CAD mask radius distinguishes small open holes (<0.82) from full-size head evidence (>=0.94 with sufficient edge support). Ambiguous cases are REVIEW. Small/occluded regions are NOT_VERIFIABLE, not absent. Thresholds are tuned to supplied examples; no independent test set, calibrated physical measurement or general-purpose CAD/photo registration is claimed. Different OpenCV builds may produce slightly different borderline results. Case 2 expected output: IDs 30/31 absent, 2/15/19/28/29/32 present, remaining 24 not verifiable. The CLI was run on both datasets; dashboard source was syntax checked, not interactively tested in this environment.

Keep the company-provided images private unless the company authorizes sharing.
