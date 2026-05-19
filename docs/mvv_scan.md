
The MVV-Scan (Multi-View Video Scan) decoder replaces the generic generic row/column 2D image scan with **domain-specific traversal patterns** explicitly designed for multi-view video grids.

Our data naturally forms a 2D grid:

* **Vertical axis (L)**: Time (Frames)
* **Horizontal axis (C)**: Viewpoint (Cameras)

Because standard 1D Mamba needs to unroll this 2D grid into a 1D sequence, *how* we flatten the grid dictates what relationships the Mamba state captures. The `multiview_scan` unrolls this grid simultaneously in **4 different patterns**, processes them independently in parallel, and merges the results.

Below are visualizations of how Mamba traverses an example grid of 3 frames and 3 cameras.

---

### Pattern 1: View-Sweep (Row-Major)

This pattern traverses all cameras at the same timestep before advancing to the next frame.

**The intuition:** Mamba builds up a comprehensive 3D understanding of the scene at time $t$ by comparing all viewpoints, and then uses that holistic scene state as the prior for time $t+1$.

```mermaid
graph LR
  subgraph g1 ["Frame 0"]
    f0c0["(t=0, cam=0)"] --> f0c1["(t=0, cam=1)"] --> f0c2["(t=0, cam=2)"]
  end
  subgraph g2 ["Frame 1"]
    f1c0["(t=1, cam=0)"] --> f1c1["(t=1, cam=1)"] --> f1c2["(t=1, cam=2)"]
  end
  subgraph g3 ["Frame 2"]
    f2c0["(t=2, cam=0)"] --> f2c1["(t=2, cam=1)"] --> f2c2["(t=2, cam=2)"]
  end
  
  f0c2 -.->|"time step"| f1c0
  f1c2 -.->|"time step"| f2c0
  
  classDef node fill:#1f2937,stroke:#6366f1,stroke-width:2px,color:#fff;
  class f0c0,f0c1,f0c2,f1c0,f1c1,f1c2,f2c0,f2c1,f2c2 node;
```

---

### Pattern 2: Temporal-Sweep (Column-Major)

This pattern watches the entire video from Camera 0, then rewinds and watches the entire video from Camera 1, and so on.

**The intuition:** Mamba learns strong, uninterrupted temporal dynamics (kinematics, momentum, physics) from a single perspective. Once it understands the motion from Camera 0, it carries that temporal "memory" when analyzing the motion from Camera 1.

```mermaid
graph LR
  subgraph g1 ["Camera 0"]
    c0f0["(cam=0, t=0)"] --> c0f1["(cam=0, t=1)"] --> c0f2["(cam=0, t=2)"]
  end
  subgraph g2 ["Camera 1"]
    c1f0["(cam=1, t=0)"] --> c1f1["(cam=1, t=1)"] --> c1f2["(cam=1, t=2)"]
  end
  subgraph g3 ["Camera 2"]
    c2f0["(cam=2, t=0)"] --> c2f1["(cam=2, t=1)"] --> c2f2["(cam=2, t=2)"]
  end
  
  c0f2 -.->|"view shift"| c1f0
  c1f2 -.->|"view shift"| c2f0

  classDef node fill:#1f2937,stroke:#10b981,stroke-width:2px,color:#fff;
  class c0f0,c0f1,c0f2,c1f0,c1f1,c1f2,c2f0,c2f1,c2f2 node;
```

---

### Pattern 3: Zigzag Temporal (The Boundary Fix)

**The Problem with Pattern 2:** Notice the dashed arrow in Pattern 2: [(cam=0, t=2) --> (cam=1, t=0)](file:///home/usuaris/imatge/jorge.pueyo/second-publication/Hamba/hamba/models/backbones/vmamba/vmamba.py#114-133). Mamba's hidden state jumps from the *end* of the movement back to the *beginning* of the movement from a slightly different angle. This massive temporal discontinuity resets the momentum.

**The Zigzag Solution**: We traverse Camera 0 forwards, Camera 1 backwards, and Camera 2 forwards.
The transition between cameras happens at the *same point in time*—just from a new angle. [(cam=0, t=2) --> (cam=1, t=2)](file:///home/usuaris/imatge/jorge.pueyo/second-publication/Hamba/hamba/models/backbones/vmamba/vmamba.py#114-133). This maintains temporal continuity perfectly across the camera boundaries.

```mermaid
graph LR
  subgraph g1 ["Cam 0 (Forward)"]
    c0f0["(cam=0, t=0)"] --> c0f1["(cam=0, t=1)"] --> c0f2["(cam=0, t=2)"]
  end
  subgraph g2 ["Cam 1 (Backward)"]
    c1f2["(cam=1, t=2)"] --> c1f1["(cam=1, t=1)"] --> c1f0["(cam=1, t=0)"]
  end
  subgraph g3 ["Cam 2 (Forward)"]
    c2f0["(cam=2, t=0)"] --> c2f1["(cam=2, t=1)"] --> c2f2["(cam=2, t=2)"]
  end
  
  c0f2 -.->|"smooth shift (t=2)"| c1f2
  c1f0 -.->|"smooth shift (t=0)"| c2f0

  classDef node fill:#1f2937,stroke:#f59e0b,stroke-width:2px,color:#fff;
  class c0f0,c0f1,c0f2,c1f0,c1f1,c1f2,c2f0,c2f1,c2f2 node;
```

---

### Pattern 4: Reverse View-Sweep

This is simply Pattern 1 completely reversed [(f2c2 --> f2c1 --> ... --> f0c0)](file:///home/usuaris/imatge/jorge.pueyo/second-publication/Hamba/hamba/models/backbones/vmamba/vmamba.py#114-133).
Mamba states are causal (they only know about the past). By including a strictly reversed sequence, we allow the final mixed output at any grid cell [(t, c)](file:///home/usuaris/imatge/jorge.pueyo/second-publication/Hamba/hamba/models/backbones/vmamba/vmamba.py#114-133) to have "seen" both the future frames and the remaining higher-indexed cameras.

---

### Why this beats the generic 2D scan (`bistssm`)

The standard generic [BiSTSSM](file:///home/usuaris/imatge/jorge.pueyo/second-publication/PoseMamba/lib/model/mambablocks.py#582-618) (Option A) uses:

1. Row forward
2. Col forward
3. Row backward
4. Col backward

While this is symmetric, its column scans (Pattern 2 above) suffer from severe timeline snapping at the edges where it jumps from $t=L$ to $t=0$.

By replacing "Column backward" with **Zigzag Temporal**, we eliminate the temporal discontinuity boundary, allowing the Mamba state vector to gracefully glide back and forth through time as it iterates through the camera views, accumulating a massive context window of continuous motion.
