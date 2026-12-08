# Problem statement 2 — Proposed location and dimension verification architecture

## Objective
Extend the presence-check prototype into a calibrated visual quality inspection pipeline that verifies part identity, placement, orientation and dimensional tolerances.

```mermaid
flowchart TD
    A[CAD geometry + part IDs + tolerances] --> B[Render reference views and expected masks]
    C[Calibrated RGB or RGB-D camera] --> D[Undistortion and image normalization]
    B --> E[Pose estimation and registration]
    D --> E
    E --> F[Part detection and instance segmentation]
    F --> G[Match actual instances to expected part IDs]
    G --> H[Presence and absence check]
    G --> I[Position and orientation check]
    G --> J[Calibrated dimensional measurement]
    H --> K[Pass / Fail / Review + annotated report]
    I --> K
    J --> K
```

1. **Reference:** Use CAD geometry, nominal physical dimensions, part identifiers, expected positions, assembly datums and engineer-defined tolerances. Render CAD in the calibrated camera viewpoint and export masks.
2. **Capture:** Use a fixed camera and controlled illumination. Calibrate intrinsics and lens distortion using a checkerboard. Use a known scale reference for planar parts or an RGB-D/stereo camera for non-planar measurements. Estimate the camera pose with fiducial markers or stable assembly landmarks (PnP with known 3D CAD correspondences).
3. **Recognition:** For a prototype, use mask-guided edge matching. For a production system, train an instance segmentation model on annotated real and synthetic CAD images, including absent, displaced and occluded parts. Match instances by part type and geometry; allow a global search so a displaced part is not automatically called missing. Use assignment matching for repeated instances.
4. **Position:** Project CAD positions into the calibrated view; compare the expected and actual part centroids or corresponding landmarks in a common coordinate frame. In 3D, use Euclidean translation error in mm and relative rotation error in degrees. IoU between expected and observed masks is a useful alignment diagnostic, but cannot independently prove dimensional correctness.
5. **Dimensions:** In a calibrated planar view, convert contour or keypoint distances to millimetres using a calibrated plane homography. For non-planar geometry, use RGB-D/stereo point clouds and fit relevant surfaces or features; align to fixed assembly datums. Compare measured length, width, diameter or other required dimension with nominal CAD values. Do not use a universal pixel-to-mm ratio when depth varies. A single uncalibrated photograph cannot establish true 3D dimensions.
6. **Decision:** Evaluate each deviation against engineering tolerances. Record missing, displaced, dimension-out-of-tolerance, or pass separately. Mark occluded, ambiguous or poorly registered instances for human review. Store annotated images, measured errors, tolerance, timestamp, and traceable part ID.
7. **Validation:** Use held-out real images with known missing/displaced parts and independently measured dimensions. Evaluate presence precision/recall/F1, segmentation IoU, position and dimensional mean absolute error, and false acceptance/rejection rates. Establish thresholds using validation rather than reporting synthetic results as production accuracy.

Example (illustrative, not company data): A bracket expected at x=50 mm is observed at x=53 mm. If the tolerance is ±1 mm, the bracket is present but its position fails. If nominal width is 20 mm and measured width is 20.2 mm with ±0.5 mm tolerance, its width passes.
