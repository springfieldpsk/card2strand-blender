# Card2Strand artist and technical artist guide

English | [简体中文](USER_GUIDE.zh-CN.md)

Card2Strand turns mesh hair cards into Blender hair curves (`CURVES`). Choose **Next Gen** when a rig, shape keys or a stable mesh cache will drive the hair. Choose **[Classic](#classic-static-hair)** for a static groom, especially when the cards lack UVs and a transverse attribute, or when roots must snap to a scalp.

**First preview** — In Object Mode, assign **Hair Cards Mesh**, return to the rest pose and click **Analyze Hair Cards**. Choose **Preview 5k**, then **Generate & Bind**. Scrub the timeline and run **Check Live Binding**. If a lock looks wrong, [check the source and flow](#troubleshooting) before adding density.

## Install one package

Download a ZIP from [Releases](https://github.com/springfieldpsk/card2strand-blender/releases). Leave it zipped. The extension declares Blender 4.2 or later. The v2.7.0 reference tests used Blender 5.3.1 on Windows. Earlier Blender releases have not all been tested.

| Package | Installation |
| --- | --- |
| `card2strand-2.7.0-ext.zip` | In **Edit → Preferences → Get Extensions**, open the top-right menu, choose **Install from Disk**, select the ZIP and enable Card2Strand. |
| `card2strand-2.7.0-legacy.zip` | For a legacy add-on setup, install this ZIP through **Preferences → Add-ons → Install from Disk** and enable it. |

Install **one variant only**. Remove or disable the previous variant before switching. In the 3D Viewport, press **N** and open **Card2Strand**. Generation requires **Object Mode**. If using the separately distributed procedural demo, play frames 1–49, render a frame in Cycles, then return to frame 1 before rebuilding.

## Prepare the source

Import the character into Blender first. Card2Strand works with Blender mesh objects. Save a working copy before separating faces, changing rig orientation or editing modifiers.

| Source | Preparation |
| --- | --- |
| Blender or FBX rig | Work at **1 Blender unit = 1 m** with **+Z up** and **−Y forward**. Check the imported size and the rig's rest pose. Keep hair weights, shape keys and UVs on the driving mesh. |
| PMX / MMD | Isolate the actual diffuse hair surfaces. Exclude duplicate additive, specular and outline shells, sometimes labeled `髮+` or `前髪+`. Inspect the faces before excluding a slot. Preserve distinct diffuse slots and their UVs on the same mesh. Separate embedded hairpins and ornaments from the body collider. |
| VRM / glTF | If the rig faces +Y, set the root armature to **XYZ Euler** and rotate the whole rig 180° around world Z, keeping the attached meshes together. For a keyed rig, preserve its transforms and use an oriented **Head Center Ref** instead. If the skull is part of Body, make a deforming face/head proxy and a separate body-only proxy for clothing clearance. Avoid testing the skull twice. |

**Head frame.** Place an Empty near the center of the cranium, above the jaw and between the ears. Orient its local +Z toward the crown and local −Y toward the nose. Assign it as **Head Center Ref** and make it follow the head for animated collision. Its position and rotation define the frame. Without a reference, classification uses world axes and an estimated center. A face collider can help when a swept-back cut leaves the forehead bare.

**Driving mesh.** Use one mesh containing the intended cards. Preserve open strips and a continuous coordinate across each strip. Closed loops, self-intersecting UVs and a single cap with no usable transverse direction need preparation. Strands bind to evaluated vertex indices. Match viewport and render subdivision levels and modifier visibility. Finish topology edits before binding.

**Collider set.** Use a clean face or head mesh for **Head Collider**. Give **Body / Clothing** its own collection containing only the body, shoulders, collar and garments that should affect hair. Check nested collections too. Keep source cards, ornaments and the head proxy outside that collection. Open garment surfaces are usable. Inspect the proxies in a turned and tilted pose before relying on them.

## Next Gen

### 1. Analyze flow and coverage

Select **Next Gen** and set **Hair Cards Mesh** explicitly, particularly in a scene with several characters. An empty source field falls back to the active mesh. Leave **UV Map** blank to use the active map.

| Across Strand | Use when |
| --- | --- |
| **Auto per Island** | Start here for a UV atlas with differently oriented islands. |
| **U** | U varies across the width. A strand follows constant U along V. |
| **V** | V varies across the width. A strand follows constant V along U. |
| **Float Attribute** | Supply a point-domain Float such as `strand_u` on the evaluated mesh. Vary it across the width and keep it approximately constant along the strand. Without UVs, use **Fallback Color**. |

Run **Analyze Hair Cards**. Read **Last Status** for island count, outer cards, skipped inner shells, paired thickness, main and cap counts, inward/low/fragment exclusions and full-head or partial coverage. A partial groom can be valid, for example a single fringe. It will not receive an automatic full crown.

Under **Topology & Shell Filter**, inspect **Deduplicate Inner Shells** separately from **Smart Card Filter**. The former pairs stitched shells. The latter uses head-relative tests on full grooms. **Skip Crown Cap Dome** is another independent control. Change one filter at a time and analyze again.

### 2. Bind a preview

1. Choose **Preview 5k** for 5,000 main strands with 28 points each. Keep **Random Seed** fixed while comparing settings.
2. Give each character a unique **Output Name**. **Replace Existing** replaces an eligible local Card2Strand result and its generated braid after generation succeeds. Duplicate and unparent a braid you want to edit independently.
3. Choose **Hide Source Hair** if you want to inspect only the strands. Keep the driving mesh in the scene.
4. Click **Generate & Bind**. Check that **Result** points to the new hair and that **Hair • Surface Follow → Hair Cards** points to the intended mesh. Pose the cards, check the silhouette from front, side and above, then run **Check Live Binding**.

Both density buttons change settings only. Return to the bind pose and click **Generate & Bind** each time you change the geometry, guides, collision setup or density.

### 3. Balance Density & Crown

**Head Radius (mm, 0 = Auto)** sets the scale for classification and shaping. If an exaggerated silhouette confuses the estimate, enter the approximate transverse skull radius in millimeters. Check the radius in the result's custom properties (`c2s_radius_mm`).

With **Regional Density** enabled, the default weights are **63 Back & Tail**, **22 Bangs**, **14 Side Locks** and **1 Accent Reserve**. These divide the main budget. Missing or untraceable regions donate their share. Keep at least one positive weight. Increase **Color Distance** to reserve strands for more distinctive hues. Ordinary sampling can also pick up those colors.

**Generate Crown** adds curves to the same object on a full head. **Extra Crown / Main** defaults to 0.21, so 50,000 main strands yield 10,500 additional crown strands. Move the seam with **Parting Bias**, adjust height with **Crown Loft** and use **Suppress Top Wisps** to reduce stray hairs near the top. Check the parting under a grazing light.

### 4. Shape secondary locks and fringe layers

Start with **Strands per Lock** (86), **Sweep** for curvature and **Spread** for volume. In **Secondary Locks**, tune **Tip Clumping** for convergence and **Tip Stagger** for less uniform ends. Use **Body Radius Scale** for apparent thickness and **Max Shift** to limit displacement. **Wisp Fraction**, **Flyaway Reach** and **Back Undercoat** affect silhouette and coverage.

Enable **Layer Front Bangs** for a fringe with a base, raised ridges and wisps. The selection uses tip positions in the head frame. Start with **Half Width** 85 mm, **Front Distance** 35 mm and **Tip Z Range** ±75 mm. Narrow the selection if side locks pick up the effect. Leave it off for a bare forehead.

### 5. Finish crown, tails and braids

Open **Crown & Long Hair**. Inspect the hairline and back in profile as well as from the camera.

| Goal | Controls and diagnosis |
| --- | --- |
| Soften a visible crown seam | **Blend Crown Roots** allocates transition strands from the crown budget. Reduce **Feather Crown Edge** if the edge covers high bangs. Tune **Temple Hairline** near the ears and **Parting Depth** along the seam. |
| Shape a ponytail | **Ponytail Gathering** pulls inner strands toward each detected tail axis. **Ponytail Fullness** restores outer volume. **Follow Tip Curl** follows existing bends. Reduce **Close Rear Gaps** to preserve intentional separations. |
| Detect a braid | **Separate Braid → Detect Crown Band** prefers a temple-to-temple arch. A matching pair of narrow descending strips can yield two side braids. Choose **Off** for a plain band or a false detection. |
| Author a braid | Choose **Curve Object**, assign **Braid Path** and draw an open Poly or Bézier spline from root to tip for each braid. Adjust width and pitch in head radii. **Band Offset** applies to automatic paths. |
| Animate a braid | **Skull Rigid** follows three upper anchors and suits a headband. **Deformable Cards** binds a shared three-ply spine to the cards. Place a hanging path near a continuous deforming surface and avoid jumps between unrelated cards. |

**Braid Variation** and **Taper Braid Ends** control weave irregularity and the finish. The default is 2,700 fibres per braid. The generated **• Braid** child has its own material and can be hidden separately. For sampled color, **Match Crown Color** blends local samples with the global median. A value of 0 uses the median.

### 6. Comb with editable guides

**Guides → From Locks** uses each lock's mean path. To direct specific locks, generate once, set **Result** to the main groom and click **Create Editable Guides** in **Guides & Bind Clearance**. This selects a Curve object with up to 48 representative open polylines and switches to **Curve Object**.

Move control points in Edit Mode, keeping each spline ordered from root to tip. Return to Object Mode and rebind. You can also assign your own **Guide Curves** with open Poly or Bézier splines of at least two points. **Influence (mm)** sets the matching radius and **Guide Strength** controls the turn. Unmatched locks retain their flow. Guides are sampled at bind time.

### 7. Set bind clearance and 3D shoulder drape

Assign the prepared colliders in **Guides & Bind Clearance**. Start with **Collider Clearance** at 2.5 mm. Root placement, displacement limits and avoiding sharp bends can take priority over the requested gap. Inspect the ears, temples, nape and collar after rebinding.

With **Body / Clothing** assigned, **Upper Z / Head Radius** limits garment corrections in the head frame. The default is −0.56. Raise it cautiously for a high collar. **Shoulder Drape** defaults to 0.75 and uses 3D surface normals to lift locks over the shoulders. Lower it toward 0 to compare the earlier clearance behavior. Recheck the profile for forward flare.

### 8. Choose live collision

With a collider selected, **Live GN Collision** is on by default. This optional Geometry Nodes pass adjusts main strands after bind clearance on each evaluated frame. Roots stay fixed. Crowns and rigid braids receive radius-aware clearance checks at bind time. Neither the crown nor a separate braid receives the live push. Inspect them during motion, especially when a deformable braid follows cards close to the body.

Leave **Collision in Viewport** on for interactive checks. Turning it off keeps the live pass for rendering and Alembic export, so viewport audits can differ from the render. Disable **Live GN Collision** and regenerate for bind-only clearance. Fast motion, narrow edges and deep penetrations can defeat ray sampling. This is not a hair dynamics or self-collision solver.

### 9. Calibrate pigment and window sheen

In **Color & Material**, enable **Sample UV Texture Color**. Leave **Texture Image** empty for per-slot diffuse sampling in Next Gen. An override applies to all slots. If the material uses a procedural or unusual node graph, check the sampled colors or supply a suitable image. Changing the source image, UVs or sampling requires regeneration.

With **Assign Principled Hair BSDF** enabled, start with **Auto Color** at 1, **Color Exposure (EV)** at 0 and **Color Saturation** at 1. Click **Build / Update Hair Material** to recalibrate from the original colors without accumulating adjustments. Exposure changes the pigment. Adjust **Roughness**, **Radial Roughness** and **Root Darkening** under your shot lighting.

**Window Sheen** adds a camera-only Kajiya–Kay highlight to the Cycles hair material. Set it to 0 to disable it. **Window Light Ref** uses local +Z for Sun, Area and Spot lights. For another object, the direction points toward it from the head reference or hair object origin. Update the material after moving or clearing the reference. Updating the main material also updates the generated braid.

### 10. Audit at delivery density

Return to the rest frame, select **Final 50k** and click **Generate & Bind**. This sets 50,000 main strands × 28 points before crown and braid additions. Save the source `.blend`. Set **Result** to the main groom.

- **Check Live Binding** checks evaluated topology, maximum root error, folded strands and shortest segment. A deformable braid reports spine tracking error. Investigate a failed frame before exporting.
- **Check Intersections** appears with colliders assigned. For each mesh, the columns count **all main strands / main strands after the first three segments / crown / separate braid if present**. For example, `12 / 3 / 1` means 12 main strands cross, three of those cross beyond the root area, and one crown strand crosses. A strand can hit several meshes.
- **Audit Frame Range** samples evenly over the scene range. **Audit Frames** defaults to 5 and accepts 2–64. Binding reports the worst error frame and the shortest segment across samples. Intersections report the worst sampled frame per mesh. The original frame and subframe are restored.

Audits use viewport evaluation. Check extreme poses and fast motion between samples. The intersection test follows strand centerlines. It can miss radius-only contact and wholly buried strands. A root-only hit near an attachment may be intentional.

### 11. Export and verify Alembic

1. In **Result**, choose the main hair. Open **Alembic Export** and choose a new `.abc` destination. The main object includes its crown.
2. Enable **Animated (Scene Range)** or set **Start Frame** and **End Frame** explicitly. Equal values export one frame. Keep **Blender 5.3 AnimTimeTag Fix** enabled for animated export unless testing a specific compatibility issue.
3. Enable **Verify Round-Trip** and click **Export Curves to Alembic (.abc)**. Blender temporarily reimports the file and checks curve and point counts, presence of `radius` and maximum absolute local coordinate error at the start, integer midpoint and end. Check **Last Status** for the frames and error.
4. For a braid, change **Result** to the **• Braid** child and repeat with a different filename. Restore the main **Result** afterward. v2.7.0 exports one selected target per operation. Keep the source scene for settings, shaders and live binding.

## Classic static hair

1. Switch to **Classic** and assign **Hair Cards Mesh**. The mode starts at **18,000 strands × 16 points**. Use **Use Evaluated Mesh** to include the current pose and modifiers.
2. Supply **Scalp Mesh** for root orientation and snapping. With no usable UVs, use **Ignore UV (Fallback Mode)** to force principal-axis and scalp-distance extraction. Assign a fallback color when texture coordinates are unavailable.
3. Run **Analyze Hair Cards**. Tune **Min Island Tris** and **Min Lock Length** for small cards. Adjust **Clump Strength**, **Curl Noise**, **Flyaway Ratio** and **Thickness Scale**.
4. Enable **Snap Roots to Scalp** and set **Max Snap Dist**. The default 36 mm protects distant tie roots. A value of 0 snaps all roots. For an initial push away from the head and neck, supply a watertight **Head Collider** and set **Collider Clearance**.
5. Click **Generate Static Hair**. Inspect the snapped and pushed counts in **Last Status**. Animate downstream if needed. In **Alembic Export**, select **Curves Object** and follow the same round-trip procedure.

## Troubleshooting

| Symptom | What to check first |
| --- | --- |
| Roots and tips are flipped | Confirm the head frame and inspect the narrow end. Use **Reverse Roots / Tips** for a globally reversed flow. If only one island is wrong, correct that island's mapping or orientation. |
| Strands travel across a strip | Try constant **U** or **V**. Check the active UV layer or supply a transverse Float point attribute. |
| Low or inward locks disappear | Check normals and the center estimate. Lower **Minimum Top / Radius** for low cards. Compare with **Smart Card Filter** off. Test shell deduplication separately and check minimum length and triangle thresholds. |
| A headband or temple lock becomes a false braid | Set **Separate Braid** to **Off**, or assign an explicit spline. A false pair can come from symmetric narrow strips. |
| Hair cuts through ears or skull | Check the face proxy, skull duplicated in Body, head reference and clearance. Compare root-only hits with shaft hits. Move guides around the ear and rebind before increasing clearance. |
| A VRM faces +Y or bangs are classified as back hair | Rotate the complete rig 180° around Z in XYZ Euler mode or orient the reference's local −Y toward the face. Reanalyze and rebind. |
| Binding reports a topology mismatch | Restore the original card mesh and matching modifier settings or return to rest and regenerate. Editing curve point counts also invalidates the binding. |
| Render and viewport differ | Match modifier levels and visibility. Enable **Collision in Viewport** for comparisons and inspect the same frame and subframe. |
| Export contains the wrong groom | An assigned **Result** or **Curves Object** takes precedence over the active selection. Set the target explicitly and use a unique filename. |

For persistent issues, copy each **Last Status** readout before the next check and follow the [reporting guidelines](../CONTRIBUTING.md). See the [attribute reference](ARCHITECTURE.md) for Geometry Nodes selections.
