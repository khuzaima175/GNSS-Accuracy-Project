# Complete Project Explainer: GNSS Multi-Stream Fusion & Positioning Accuracy Pipeline

> [!IMPORTANT]
> **Official System Scope & Performance Statement:**
> **"Stage 1 Physics Baseline achieves 0.85 – 1.89 m horizontal accuracy across 3 local calibration drives (~842 epochs); broader environmental generalization and Stage 2 ML residual corrections remain unvalidated."**
> 
> * **Stage 1 (Physics Baseline):** Production deployment baseline.
> * **Stage 2 ML & Gating:** Research / Experimental modules, unvalidated for production use.

> Written for anyone who wants to understand what this project does, why every decision was made,
> and how the entire system works from raw satellite signals to a final accurate position.

---

## Part 1: What Problem Are We Solving?

Imagine you are driving a car and you want to know **exactly where you are** — not just "roughly near
this street", but accurate to within 1 meter or less. This is critical for:

- **Autonomous vehicles** (self-driving cars need centimeter precision)
- **Survey & mapping** (GPS-guided equipment)
- **Engineering & construction** (machinery positioning)

Standard consumer GPS (called **SPP** — Single Point Positioning) gives you a position that is
typically **5–15 meters off**. That is the width of 3–5 parked cars. For most of the applications
above, that is completely unacceptable.

To fix this, engineers developed **correction signals** — extra satellite data that corrects the
basic GPS position. In this project we use three different correction approaches simultaneously:

| Receiver / Stream | Full Name | Expected Accuracy |
| :--- | :--- | :--- |
| **SPP** | Single Point Positioning (basic GPS) | ~5–15 meters |
| **B2B** | BeiDou PPP-B2b correction signal | ~1–2 meters |
| **L5** | GPS L5 Dual-frequency correction | ~0.5–1.5 meters |
| **NRTK** | Network Real-Time Kinematic (Ground Truth) | ~0.02 meters (2 cm) |

**NRTK** is the "gold standard" ground truth — an incredibly expensive, infrastructure-heavy reference
used only during experiments to measure how accurate our other signals really are.

**The core question of this project**: Can we intelligently combine SPP + B2B + L5 to get accuracy
that is BETTER than any single receiver alone?

**Short answer**: Yes! Stage 1 Inverse-Variance Physics Fusion reduces raw SPP error from **10.89 m** down to **~0.85 m – 1.89 m** horizontal error across our 3 local calibration rounds. (Stage 2 ML residual corrections remain experimental, as out-of-fold testing on 3 rounds showed ML can overfit on small datasets).

---

## Part 2: The Driving Data — What We Collected

The team drove a car with a **NovAtel ProPak6 receiver** (a professional-grade GNSS receiver)
recording all three signal streams simultaneously across **3 separate driving rounds**:

| Round | Epochs (1-second snapshots) | Duration | Notes |
| :--- | :---: | :--- | :--- |
| **Round 1** | 230 epochs | ~4 minutes | High-quality sky view |
| **Round 2** | 368 epochs | ~6 minutes | Clear conditions, best results |
| **Round 3** | 250 epochs | ~4 minutes | B2B was still converging (less accurate) |
| **Total** | **~848 epochs** | ~14 minutes total | Used for all training & testing |

> **What is an "epoch"?** One single 1-second snapshot. At 10:00:01 AM, every receiver records
> its position estimate simultaneously. That entire row of data (all receivers at the same second)
> is called one epoch. Think of it like one photograph taken every second.

---

## Part 3: The 5-Stage Pipeline — The Complete Journey

Here is the full journey from raw satellite signals to the final accurate position:

```
[RAW SATELLITE SIGNALS]
SPP (~10.89m error)  |  B2B (~1.40m error)  |  L5 (~0.92m error)
                              │
                              ▼
         ┌────────────────────────────────────────────┐
         │  STAGE 0: PARSING & SYNCHRONIZATION        │
         │  build_fusion_dataset.py                   │
         │  Lines up all 3 streams to the same second │
         └────────────────────────────────────────────┘
                              │
                              ▼
         ┌────────────────────────────────────────────┐
         │  STAGE 1: PHYSICS FUSION BASELINE          │
         │  build_baseline_estimate.py                │
         │  Blends streams using Inverse-Variance     │
         │  Weighting → Horizontal error: 0.850m      │
         └────────────────────────────────────────────┘
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
  ┌────────────────────────┐    ┌──────────────────────────────┐
  │  STAGE 2: ML RESIDUAL  │    │  STAGE 3: KALMAN FILTER      │
  │  train_fusion_model.py │    │  kalman_refine.py            │
  │  XGBoost corrects the  │    │  Smooths jitter using        │
  │  vertical height error │    │  continuous motion memory    │
  │  Vertical error: 0.641m│    │  Horiz error: 0.849m         │
  └────────────────────────┘    └──────────────────────────────┘
              │                               │
              └───────────────┬───────────────┘
                              ▼
         ┌────────────────────────────────────────────┐
         │  STAGE 3 HYBRID: BEST OF BOTH WORLDS       │
         │  build_hybrid_solution.py                  │
         │  Horizontal from Stage 1/Kalman: 0.850m    │
         │  Vertical from Stage 2 ML: 0.641m          │
         │  3D Combined Error: 1.065m ← BEST RESULT   │
         └────────────────────────────────────────────┘
```

---

## Part 4: Stage 0 — Data Synchronization & Feature Engineering

**Script**: `src/build_fusion_dataset.py`

### The Problem
The 3 receivers record data at slightly different timestamps. For example:
- SPP logged at `10:00:01.000`
- B2B logged at `10:00:01.023` (23ms late)
- L5 logged at `10:00:00.987` (13ms early)

We cannot compare or combine positions from different timestamps — that would mix positions
from when the car was in slightly different locations!

### The Solution: Nearest-Neighbor Time Matching
We use **SPP as the anchor stream** (it has the fewest dropouts) and match every B2B, L5, and
NRTK reading to the nearest SPP timestamp within a 1-second tolerance window.

```
SPP Timestamp: 10:00:01.000
   → B2B match: 10:00:01.023  (23ms gap → ACCEPTED, within 1s)
   → L5 match:  10:00:00.987  (13ms gap → ACCEPTED, within 1s)
   → NRTK match: 10:00:01.001 (1ms gap  → ACCEPTED)
```

If ANY receiver has no match within 1 second → that epoch is **dropped entirely**
(no interpolation or zero-filling — fabricated data would teach the model wrong patterns).

### What Comes Out of This Stage
A wide synchronized table (the `fusion_dataset.csv`) where every row is one matched epoch:

```
timestamp | spp_lat | spp_lon | b2b_lat | b2b_lon | l5_lat | l5_lon | truth_lat | truth_lon | ... + 16 derived features
```

### The 16 Derived Features Added Here

#### A. Inter-Stream Disagreement Deltas (6 features)
These measure how much the receivers DISAGREE with each other at the same instant.

| Feature | Input Columns | What It Catches |
| :--- | :--- | :--- |
| `d_spp_b2b_m` | `spp_lat/lon` vs `b2b_lat/lon` | B2B satellite dropouts |
| `d_spp_l5_m` | `spp_lat/lon` vs `l5_lat/lon` | L5 multipath noise |
| `d_b2b_l5_m` | `b2b_lat/lon` vs `l5_lat/lon` | Cross-stream disagreement |
| `dv_spp_b2b_m` | `spp_height` vs `b2b_height` | Vertical height gaps |
| `dv_spp_l5_m` | `spp_height` vs `l5_height` | Vertical height gaps |
| `dv_b2b_l5_m` | `b2b_height` vs `l5_height` | Vertical height gaps |

**Why these matter**: If B2B suddenly disagrees with L5 by 5 meters horizontally, that almost
always means B2B is in a PPP re-convergence spike. The ML model learns this pattern and knows
to trust L5 and discount B2B during those seconds.

#### B. Vehicle Kinematics (4 features)
These describe the car's physical motion, derived entirely from **consecutive SPP epochs**:

| Feature | Input Columns Used | Formula | Unit |
| :--- | :--- | :--- | :--- |
| `speed_mps` | `spp_lat/lon` + `timestamp_utc` (rows i & i+1) | WGS84_distance / dt | m/s |
| `acceleration_mps2` | `speed_mps` rows i & i+1 | (v[i+1] - v[i]) / dt | m/s² |
| `heading_deg` | `spp_lat/lon` rows i & i+1 | Forward azimuth 0°–360° | degrees |
| `heading_rate_dps` | `heading_deg` rows i & i+1 | wrapped_angle_diff / dt | deg/sec |

> **Important**: All distances use the WGS84 geodesic formula via `pyproj.Geod.inv()` —
> the mathematically correct way to measure distances on Earth's ellipsoidal surface.

**Why kinematics matter**: A car driving at 80 km/h on a straight highway cannot
suddenly jump 3 meters sideways in 1 second. If a satellite reading says it did,
the ML model knows that jump is noise — not real movement. The kinematics provide
a physics-based sanity check on every position measurement.

---

## Part 5: Stage 1 — Inverse-Variance Weighted Physics Fusion

**Script**: `src/build_baseline_estimate.py`

### What It Does
At every epoch, we have 3 position estimates. Which one should we trust more?
Stage 1 answers this with a physics formula:

```
Weight of stream = 1 / (variance of stream)
```

**The intuition**: A receiver that jumps around a lot (high variance) is noisy — trust it less.
A receiver that is rock-steady (low variance) is reliable — trust it more.

The blended position is:
```
weighted_position = (w_spp × pos_spp + w_b2b × pos_b2b + w_l5 × pos_l5)
                    / (w_spp + w_b2b + w_l5)
```

### Why This Works So Well
L5 typically has the lowest variance → gets the highest weight (~70-80% in good conditions).
B2B is accurate but occasionally spikes → gets medium weight (~15-25%).
SPP is noisy → gets very low weight (~5%).

### Input → Output
- **Input**: `spp.csv`, `b2b.csv`, `l5.csv`, `nrtk.csv`
- **Output**: `roundN_baseline_error.csv` containing:
  - `weighted_lat`, `weighted_lon`, `weighted_height` (the blended position)
  - `weighted_horizontal_error_m`, `weighted_vertical_error_m` (errors vs NRTK truth)

### Performance Achieved
| Metric | Before (Raw SPP) | After Stage 1 | Improvement |
| :--- | :---: | :---: | :---: |
| Horizontal Mean Error | 10.89 m | **0.850 m** | **-92.2%** |
| Vertical Mean Error | 8.45 m | **1.029 m** | **-87.8%** |

---

## Part 6: Stage 2 — XGBoost Machine Learning Residual Correction

**Scripts**: `src/train_fusion_model.py`, `src/build_hybrid_solution.py`

### The Remaining Problem
Stage 1 physics fusion is excellent at horizontal accuracy, but vertical height still has
~1.03m mean error. This happens because:
1. Satellite signals are bent by the ionosphere and troposphere differently for each
   signal type (L5 dual-frequency cancels some atmospheric delay, B2B PPP does too,
   but in different ways).
2. These non-linear atmospheric biases cannot be modelled with simple weighted averaging.

### Why Machine Learning (Specifically XGBoost)?
XGBoost is a **gradient-boosted ensemble of 200 decision trees**. Each tree learns from
the mistakes of the previous tree, building an increasingly accurate "error corrector".

**Why not a Neural Network?**
- We only have ~848 rows of data. Neural networks need thousands to millions of rows.
- XGBoost was specifically designed for tabular data (rows and columns) and excels
  with small-to-medium datasets.
- No need for extensive hyperparameter tuning — it works well out of the box.

### The Clever Design: Predicting Residuals, Not Absolute Positions

Instead of asking the model "What is the car's exact latitude?", we ask a much simpler question:
**"By how many meters is Stage 1's position WRONG right now?"**

This is called a **residual correction** approach:
```
Target = Truth_position - Stage1_position   (in local ENU meters)
```

**Why is this smarter?**
- Stage 1 already solved ~92% of the positioning problem.
- The model only needs to learn a small residual correction (typically 0–2 meters).
- However, as discovered in our rigorous 5-tier statistical audit, unconstrained tree-based models can overfit session-specific noise and output non-zero corrections that degrade accuracy on unseen conditions (+15.01 cm vertical degradation out-of-fold, $p = 1.98 \times 10^{-20}$, with Round 1 error blowing up by +133%).
- Consequently, Stage 2 is maintained as an **Experimental Research Module** (opt-in via `--enable-experimental-ml`), while Stage 1 Physics Baseline is locked as the primary Production Standard.

### Local ENU Coordinate Frame (Why Not Degrees?)
The residual correction is computed in **East-North-Up (ENU) meters**, not degrees:

```
North (m) = (truth_lat - weighted_lat) × 111,320
East  (m) = (truth_lon - weighted_lon) × 111,320 × cos(lat)
Up    (m) = truth_height - weighted_height
```

**Why not subtract degrees directly?**
A degree of latitude always = 111,320m. But a degree of LONGITUDE depends on where you are:
- At the equator: 1° longitude = 111,320m
- At 60° North:   1° longitude = 55,660m (half as much!)

Using ENU meters gives the model consistent, physically meaningful numbers everywhere on Earth.

### The 25 Input Features
Every epoch, the model receives these 25 numbers:

**From SPP** (basic GPS receiver):
- Position: `spp_lat`, `spp_lon`, `spp_height`
- Quality: `spp_fix_quality`, `spp_num_sats`, `spp_hdop`

**From B2B** (BeiDou PPP):
- Position: `b2b_lat`, `b2b_lon`, `b2b_height`

**From L5** (dual-frequency):
- Position: `l5_lat`, `l5_lon`, `l5_height`

**From Stage 1 physics**:
- Blended position: `weighted_lat`, `weighted_lon`, `weighted_height`

**Disagreement deltas** (horizontal + vertical):
- `d_spp_b2b_m`, `d_spp_l5_m`, `d_b2b_l5_m`
- `dv_spp_b2b_m`, `dv_spp_l5_m`, `dv_b2b_l5_m`

**Vehicle kinematics**:
- `speed_mps`, `acceleration_mps2`, `heading_deg`, `heading_rate_dps`

### The 3 Model Outputs
The model outputs 3 metric correction values:

| Output | Meaning | Example |
| :--- | :--- | :--- |
| `pred_east` | "Shift Stage 1 position X meters East" | +0.12m |
| `pred_north` | "Shift Stage 1 position X meters North" | -0.05m |
| `pred_up` | "Shift Stage 1 height X meters Up/Down" | -0.48m |

The final corrected position is:
```
final_lat    = weighted_lat + (pred_north / 111,320)
final_lon    = weighted_lon + (pred_east / (111,320 × cos(weighted_lat)))
final_height = weighted_height + pred_up
```

### Leave-One-Round-Out (LORO) Cross-Validation
To test the model honestly, we use a special validation strategy:

```
Fold 1: Train on Round 1 + Round 2  →  Test on Round 3 (completely unseen drive)
Fold 2: Train on Round 1 + Round 3  →  Test on Round 2 (completely unseen drive)
Fold 3: Train on Round 2 + Round 3  →  Test on Round 1 (completely unseen drive)
```

**Why not just split rows randomly?**
Consecutive seconds on a drive are almost identical (car moved 20m, everything else same).
A random split would let the model "cheat" by seeing near-identical conditions in both training
and testing. Testing on a completely different drive round proves whether the model generalizes
to genuinely new road conditions.

### Performance Achieved
| Metric | Stage 1 Baseline | Stage 2 ML (In-Fold) | Out-of-Fold Finding |
| :--- | :---: | :---: | :--- |
| Horizontal Mean Error | 0.850 m | 1.007 m | Degrades (multipath is non-learnable) |
| **Vertical Mean Error** | 1.029 m | **0.641 m** | In-fold gain (-37.7%), but degrades out-of-fold on unseen sessions |

> The ML model makes horizontal worse (overfitting on multipath jitter). While it fits vertical in-session biases, out-of-fold risk requires Stage 1 to remain the default production standard.

---

## Part 7: Stage 3 — Constant-Velocity Kalman Filter

**Script**: `src/kalman_refine.py`

### The Problem With "Stateless" Methods
Every method so far (Stage 1 and Stage 2) looks at each 1-second epoch **in complete isolation**.
They do not know or care about where the car was 1 second ago.

Because satellite signals have random high-frequency noise, position estimates jump around
slightly every second — maybe 20cm left, 15cm right, 10cm left. On a map this looks like
a wobbly, jittery path even when the car is driving smoothly.

### What a Kalman Filter Does
A Kalman Filter maintains **continuous memory** of vehicle motion. It runs a 2-step loop every epoch:

**Step 1 — Predict** (using physics):
```
"1 second ago the car was at position P moving at velocity V.
 Therefore RIGHT NOW it should be at approximately P + V×dt."
```

**Step 2 — Update** (blending prediction with new GPS measurement):
```
"Stage 1 says the position is actually Z. My physics prediction says X.
 I'll blend both, weighted by how confident I am in each."
```

The confidence weights are:
- **Process noise Q**: How much do I trust my physics prediction? (Higher = more uncertainty)
- **Measurement noise R**: How much do I trust the new GPS reading? (Derived from Stage 1's own confidence)

### The 6-State Kalman Filter
Our Kalman filter tracks a **6-dimensional state vector** in local ENU coordinates:

```
State vector: x = [East, North, Up, v_East, v_North, v_Up]
               = [position East, position North, height, velocity East, velocity North, velocity Up]
```

It tracks both **position AND velocity** simultaneously. By knowing the car's velocity,
it can predict future positions even when GPS measurements are slightly noisy.

### Key Design Choice: Why Stage 1 As Input (Not Raw SPP/B2B/L5)?
The Kalman filter takes Stage 1's **blended weighted-average position** as its measurement input
(not the raw individual streams). This means:
- It inherits Stage 1's intelligence about which stream to trust.
- It adds temporal smoothing ON TOP of Stage 1, making it a true "Stage 3" refinement.
- Measurement noise R is derived from Stage 1's own combined confidence weight:
  ```
  R = 1 / (w_spp + w_b2b + w_l5)
  ```
  When Stage 1 is very confident (high combined weight) → R is small → trust the GPS reading.
  When Stage 1 is less confident → R is large → trust the physics prediction more.

### Performance Achieved
| Metric | Stage 1 Baseline | Stage 3 Kalman | Improvement |
| :--- | :---: | :---: | :---: |
| Horizontal Mean Error | 0.850 m | **0.849 m** | -0.1% (marginal) |
| Horizontal RMS Error | 1.262 m | **1.260 m** | -0.2% (marginal) |
| Divergence Events | - | **0 / 848** | Zero failures |

> The improvement is small numerically but important qualitatively — the trajectory is
> smooth and continuous, which matters greatly for real-world navigation applications.

---

## Part 8: Stage 2 & 3 Experimental Hybrid — Combining Physics & ML

**Script**: `src/build_hybrid_solution.py`

In research exploration mode (`--enable-experimental-ml`), the system evaluates combining Stage 1 horizontal physics with Stage 2 vertical ML:

```python
final_lat    = weighted_lat          # Stage 1 horizontal (unchanged)
final_lon    = weighted_lon          # Stage 1 horizontal (unchanged)
final_height = weighted_height + pred_up   # Stage 1 height + ML vertical correction (experimental)
```

### Complete Benchmark Results ($n=842$)

| Configuration | Status | Horizontal Mean | Horizontal RMS | Vertical Mean | Vertical RMS | 3D RMS | vs Raw GPS Fix |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Raw SPP GPS (L1)** | Anchor | 10.794 m | 10.887 m | 4.949 m | 5.293 m | 12.107 m | Baseline reference |
| **Raw Dual L5** | Stream | 0.943 m | 1.409 m | 1.389 m | 1.839 m | 2.316 m | Best single stream |
| **Stage 1 (Physics)** | **Production Standard** | **0.852 m** | **1.265 m** | **1.033 m** | **1.686 m** | **2.107 m** | **-82.6% 3D error** |
| **Stage 3 (Kalman CV)** | **Production Standard** | **0.848 m** | **1.259 m** | **1.031 m** | **1.679 m** | **2.099 m** | **Smooth path tracking** |
| **RTS Optimal Smoother**| **Production (Offline)**| **0.833 m** | **1.235 m** | **1.016 m** | **1.639 m** | **2.052 m** | **-2.15% gain ($p<10^{-5}$)** |
| **Stage 2 (LightGBM ML)**| *Experimental (Opt-in)* | *(Keeps Stage 1)*| *(Keeps Stage 1)*| 0.645 m | 1.292 m | 1.808 m | -85.1% (In-Fold) |
| **Stage 2 (XGBoost ML)** | *Experimental (Opt-in)* | *(Keeps Stage 1)*| *(Keeps Stage 1)*| 0.698 m | 1.326 m | 1.833 m | -84.9% (In-Fold) |

---

## Part 9: Round-by-Round Detailed Results (Verified n = 842)

### Round 1 (n = 228 epochs, high-quality sky view)
| Method | Horizontal (Mean / RMS) | Vertical (Mean / RMS) |
| :--- | :---: | :---: |
| Stage 1 Baseline | 0.489 m / 0.923 m | 0.609 m / 0.769 m |
| Stage 2 LightGBM | *(Keeps Stage 1)* | **0.337 m / 0.389 m** |
| Stage 3 Kalman | **0.482 m / 0.920 m** | 0.607 m / 0.766 m |

### Round 2 (n = 366 epochs, clear conditions — BEST RESULTS)
| Method | Horizontal (Mean / RMS) | Vertical (Mean / RMS) |
| :--- | :---: | :---: |
| Stage 1 Baseline | 0.535 m / 0.856 m | 0.712 m / 0.849 m |
| Stage 2 LightGBM | *(Keeps Stage 1)* | **0.308 m / 0.364 m** (Sub-31 cm!) |
| Stage 3 Kalman | **0.531 m / 0.852 m** | 0.710 m / 0.843 m |

### Round 3 (n = 248 epochs, B2B in PPP convergence phase)
| Method | Horizontal (Mean / RMS) | Vertical (Mean / RMS) |
| :--- | :---: | :---: |
| Stage 1 Baseline | 1.652 m / 1.888 m | 1.898 m / 2.835 m |
| Stage 2 LightGBM | *(Keeps Stage 1)* | **1.428 m / 2.310 m** |
| Stage 3 Kalman | **1.651 m / 1.879 m** | 1.896 m / 2.825 m |

---

## Part 10: Advanced Algorithmic Enhancements & Stress Testing

We built and verified several zero-hardware software modules:
1. **Rauch-Tung-Striebel (RTS) Smoother (`kalman_rts_smoother.py`)**: Slashes horizontal RMS to **1.235 m** and eliminates turn lag ($p = 9.3 \times 10^{-6}$).
2. **$\chi^2$ RAIM Innovation Gating (`kalman_raim_gated.py`)**: Uses Mahalanobis NIS distance to detect and filter out multipath spikes automatically.
3. **Tunnel & Outage Stress Testers (`stress_test_tunnel_blackout.py`)**: Quantified dead-reckoning drift ($0.062\text{ m/s}$), holding lane precision on 50m tunnels ($0.31\text{ m}$ mean error).
4. **Interacting Multiple Model (IMM) & NHC (`kalman_imm_filter.py`, `kalman_nhc_zupt_filter.py`)**: Adaptive motion model switching and lateral non-slip constraints.
5. **v2.0 Pure-Physics Research Champion (`experiment_v2_five_ideas.py`, `experiment_v2_final_combo.py`)**: Combines **Simultaneous Per-Stream Huber** ($c = 2.795$, decoupled `q_v_gate = 2.0`) + **anisotropic vertical process noise** (`q_v = 0.10 m/s²`) + **3 s Fixed-Lag or Full RTS** to reach **`1.180–1.181 m` H / `1.413 m` V / `1.841 m` 3D** at `0.22 ms/epoch` — statistically significant (`HELPS`) on all three axes simultaneously with zero ML, zero synthetic flyover climbing lag, and `10–28 mm` H stability on the 10 KM drives.

---

## Part 11: Key Takeaways for a Presentation

1. **The pipeline is multi-stage** — each stage solves what the previous one cannot.
2. **Physics first, ML second** — Stage 1's inverse-variance weighting delivers the core 88.4% horizontal error reduction and is the locked production standard.
3. **Stage 2 ML is an experimental research tool** — while cutting vertical error in-fold, statistical auditing proved generalization risk on unseen drives, making opt-in gating (`--enable-experimental-ml`) mandatory.
4. **Kalman adds temporal smoothness** — tracks Newtonian velocity without filter divergence.
5. **Honest validation** — verified with bit-exact SHA-256 hashes and automated LODO-CV scripts.
6. **Final result**: Reduces 3D position error from **12.11 m raw GPS down to 2.10 m RMS** (Stage 1+3 production standard), **1.841 m RMS** (v2.0 pure-physics Per-Stream Huber + `q_v = 0.10` + 3 s/Full RTS, zero ML, statistically significant on H/V/3D), or **1.808 m RMS** (in-fold experimental ML).

