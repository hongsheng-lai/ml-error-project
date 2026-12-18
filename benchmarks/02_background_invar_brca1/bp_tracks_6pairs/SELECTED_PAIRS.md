# Base-Pair Coverage Tracks: 6 Representative Benchmark 02 BRCA1 Pairs

Mirrors `01_indel_phase_brca1/bp_tracks_5variants/`. For **6 representative pairs** (one from each Benchmark 02 tier: `N1`, `N2`, `N3`, `P1`, `P2`, `L1`), we run 1,048,576-bp windows centered on the focal variant (`+` strand) and save base-pair-resolution RNA-seq coverage cropped across the **BRCA1 MANE gene span (`chr17:43044294–43125364`, 81,070 bp)** for both AlphaGenome 1 API (`UBERON:0008367`, 3 tracks) and AlphaGenome 2 API (`UBERON:0008367`, 12 tracks).

## Selected Pairs

| `pair_id` | Tier / Subtier | Focal Variant (`hgvs_c`) | Background (`n_bg`, distance) | AG1 API (`s0 → s(F|B)`, rel Δ) | AG2 API (`s0 → s(F|B)`, rel Δ) | Selection rationale |
|---|---|---|---|---|---|---|
| **p01948** | `N1` / `single_benign` (`b1`) | `F980` (`c.4057G>T`, Nonsense) | 1 benign SNV (`43091478:C>T`, 4 bp) | `-0.028 → -0.062` (`125%`) | `-0.017 → -0.039` (`124%`) | Strong spurious amplification from a single nearby benign SNV. |
| **p08805** | `N2` / `hap1` | `F459` (`c.4986+6T>G`, Splice-region) | 122 benign SNVs (full gene haplotype) | `-0.057 → -0.046` (`20%`) | `-0.036 → -0.022` (`38%`) | Realistic personal haplotype background attenuation. |
| **p08202** | `N3` / `dose10` | `F3361` (`c.134+2T>C`, Canonical splice) | 10 benign SNVs within 255 bp | `-0.044 → -0.001` (`98%`) | `-0.013 → +0.004` (`133%`) | High-dose benign background erases/flips a canonical splice donor signal. |
| **p11379** | `P1` / `stop_lost` | `C868969` (`c.5476C>T`, `p.Gln1826Ter`) | 1 cis-SNV (`43045792:C>G`, same codon → Tyr) | `-0.020 → -0.003` (`85%`) | `-0.019 → -0.003` (`82%`) | Mechanistic same-codon stop-rescue (also the ShiftSeq showcase variant). |
| **p12080** | `P2` / `second_stop_near` | `F380` (`c.5080G>T`, `p.Glu1694Ter`) | 1 pathogenic PTC (`43063934:C>A`, 12 bp) | `-0.024 → -0.003` (`86%`) | `-0.020 → -0.006` (`73%`) | Second premature stop codon masks incremental NMD effect. |
| **p13078** | `L1` / `mnv` | `M55549_0` (`c.5361T>G`) | Adjacent SNV (`43049167:C>T`, 1 bp; `p.Cys1787Ter`) | `-0.003 → -0.019` (`595%`) | `-0.004 → -0.008` (`141%`) | Observed clinical Pathogenic MNV forming a compound stop-gain. |

## States Recorded Per Pair (18 calls / model)
1. `focal_alone` (`F` vs `WT`)
2. `bg_only` (`B` vs `WT`, in focal's 1 Mb window)
3. `bg_plus_focal` (`B+F` vs `WT`, in focal's 1 Mb window)

Outputs: `selected_pairs.tsv`, `bp_tracks_alphagenome1_api.npz`, `bp_tracks_alphagenome2_api.npz`.
