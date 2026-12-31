# Strict re-audit — 22 Dec 2026
**Original experimentally evidenced score: 64.5/100 (from supplied audit). No increase awarded.** The exact original per-category marks and weights were not included in the current attachments, so a falsely precise weighted rescore would be misleading. Retain 64.5/100 provisionally until actual V3 results and the original rubric are available.

| Criterion | Re-audit judgment |
|---|---|
| Problem relevance | MD4 preserved; clinically relevant research problem, not clinical deployment |
| Understanding | Better articulated causal split between localization, prompting, objective, and gate |
| Literature | Original survey preserved; no new systematic evidence |
| Dataset quality | Source/target patient/site checks; real corrected affine and labels still need local confirmation |
| Architecture | 70,208 adapter parameters historical evidence; 2.5D locator/ROI TTA implemented, untested |
| Training | Real HK/BIDMC adapter evidence preserved; V3 not trained |
| Segmentation | HK B1 76.61%, B8 76.94%; BIDMC B1 63.60%, B8 63.14%; no new Dice |
| Generalization | Only HK (exploratory) and BIDMC completed historically; four pending |
| Novelty | Selective safety remains central; new gate hypothesis not yet validated |
| Demonstrated safety | HK B8 accepts 162/162; BIDMC B8 accepts 82/93 material harms; AUROC .5534. No improvement demonstrated |
| Experimental validity | Source-only stage separation and fixed variants improved structurally, but local verification and matched original gates still pending |
| Reproducibility | Immutable inventory, run namespaces, hashes, sealed artifacts and offline evaluation implemented; legacy provenance incomplete |
| Prototype readiness | Original prototype preserved; V3 is a runnable-design research candidate only, subject to local compatibility tests |
| Publication readiness | Not ready. Need full controlled baselines, six-site evidence, independent confirmation, matched controls, statistical reporting |

Key audit bottleneck: automatic localization. Historical HK oracle 93.30% vs automatic 76.61%; BIDMC detected foreground recall 65.90% (89 misses of 261); no box gives no mask. Gate drift insufficient; calibration is now source-only multifeature but may disable adaptation. Always-reject does not validate novelty. 
The original B0–B8 metrics remain historical. HK B4/B8 equal and BIDMC B8 worse than B1. No V3 scores. 
**Implementation readiness:** statically verified research implementation; local end-to-end training/inference pending, not production or publication ready.  
**Experimental readiness:** original two completed sites only; zero completed V3 folds. No reliable claim of performance, AUROC, generalization, VRAM, or clinical safety. 
Unresolved: exact same-rubric scoring until original rubric supplied; full original-matched gate comparison, externally independent dataset, nnU-Net/full fine-tune, cardiac M&Ms, OOF source locator prompts, isolated live GPU inference test, stronger patient/site uncertainty statistics, complete legacy artifact provenance and restartable epoch-level training.
