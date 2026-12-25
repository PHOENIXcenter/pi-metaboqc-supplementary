"""Frozen correction scorecard for the three-batch plasma example.

Source: examples/tutorial_output/03_Corrected_Data/Weight_Sensitivity/Correction_Weight_Sensitivity_Scorecard.json
SHA-256: a0b87afd1470809a963ea10a78665e65b43c1958c5e9bb4de04a6135f69aa34a
The previous supplementary snapshot predates the corrected MetaNorm and WaveICA results.
"""
import json

SCORECARD = json.loads(r'''{
  "schema_version": 1,
  "stage": "correction",
  "profile": "oof_scored",
  "components": [
    "qc_performance",
    "heldout_qc_gain",
    "oof_consistency",
    "sample_structure"
  ],
  "supported_components": [
    "qc_performance",
    "heldout_qc_gain",
    "oof_consistency",
    "sample_structure"
  ],
  "default_weights": {
    "qc_performance": 0.4,
    "heldout_qc_gain": 0.2,
    "oof_consistency": 0.2,
    "sample_structure": 0.2
  },
  "weight_provenance": {
    "raw_ratios": {
      "qc_performance": 4.0,
      "heldout_qc_gain": 2.0,
      "oof_consistency": 2.0,
      "sample_structure": 2.0
    },
    "normalized": {
      "qc_performance": 0.4,
      "heldout_qc_gain": 0.2,
      "oof_consistency": 0.2,
      "sample_structure": 0.2
    },
    "components": [
      "qc_performance",
      "heldout_qc_gain",
      "oof_consistency",
      "sample_structure"
    ],
    "sum": 1.0,
    "require_all": true
  },
  "tie_breakers": [
    {
      "column": "oof_consistency",
      "ascending": false
    },
    {
      "column": "heldout_qc_gain",
      "ascending": false
    },
    {
      "column": "oof_rsd_gap",
      "ascending": true
    },
    {
      "column": "oof_d_ratio_gap",
      "ascending": true
    },
    {
      "column": "runtime_seconds",
      "ascending": true
    },
    {
      "column": "eval_rsd",
      "ascending": true
    },
    {
      "column": "method",
      "ascending": true
    }
  ],
  "candidates": [
    {
      "method": "SERRF",
      "eligible": true,
      "ineligibility_reason": null,
      "components": {
        "qc_performance": 0.73076978326057,
        "heldout_qc_gain": 0.2050048779179606,
        "oof_consistency": 0.6141593743088625,
        "sample_structure": 0.8791060402561302
      },
      "tie_break_values": {
        "oof_consistency": 0.6141593743088625,
        "heldout_qc_gain": 0.2050048779179606,
        "oof_rsd_gap": 0.3986370029736595,
        "oof_d_ratio_gap": 0.3730442484086156,
        "runtime_seconds": 17.451548299985006,
        "eval_rsd": 0.045532790135839565,
        "method": "SERRF"
      }
    },
    {
      "method": "RUV-III",
      "eligible": true,
      "ineligibility_reason": null,
      "components": {
        "qc_performance": 0.5049989044499005,
        "heldout_qc_gain": 0.11256369991925996,
        "oof_consistency": 0.8702386938241474,
        "sample_structure": 0.865250348768107
      },
      "tie_break_values": {
        "oof_consistency": 0.8702386938241474,
        "heldout_qc_gain": 0.11256369991925996,
        "oof_rsd_gap": 0.1328293889297883,
        "oof_d_ratio_gap": 0.12669322342191694,
        "runtime_seconds": 2.4544161000521854,
        "eval_rsd": 0.10795687017167636,
        "method": "RUV-III"
      }
    },
    {
      "method": "WaveICA 2.0",
      "eligible": true,
      "ineligibility_reason": null,
      "components": {
        "qc_performance": 0.11993908257033144,
        "heldout_qc_gain": 0.04640847720148238,
        "oof_consistency": 0.8810140311934463,
        "sample_structure": 0.6946966503020772
      },
      "tie_break_values": {
        "oof_consistency": 0.8810140311934463,
        "heldout_qc_gain": 0.04640847720148238,
        "oof_rsd_gap": 0.11215260926846558,
        "oof_d_ratio_gap": 0.051292461657582986,
        "runtime_seconds": 3.606421099975705,
        "eval_rsd": 0.19285172200177214,
        "method": "WaveICA 2.0"
      }
    },
    {
      "method": "QC-RLSC",
      "eligible": true,
      "ineligibility_reason": null,
      "components": {
        "qc_performance": 0.6855975623396793,
        "heldout_qc_gain": 0.13164986458340594,
        "oof_consistency": 0.47317384777487187,
        "sample_structure": 0.9218951510233591
      },
      "tie_break_values": {
        "oof_consistency": 0.47317384777487187,
        "heldout_qc_gain": 0.13164986458340594,
        "oof_rsd_gap": 0.5475318299781273,
        "oof_d_ratio_gap": 0.5061204744721289,
        "runtime_seconds": 47.03545269998722,
        "eval_rsd": 0.05670844405157411,
        "method": "QC-RLSC"
      }
    },
    {
      "method": "MetaNorm-rLOESS",
      "eligible": true,
      "ineligibility_reason": null,
      "components": {
        "qc_performance": 0.598746532955475,
        "heldout_qc_gain": 0.046940675350648,
        "oof_consistency": 0.7039415729974867,
        "sample_structure": 0.9194031851791613
      },
      "tie_break_values": {
        "oof_consistency": 0.7039415729974867,
        "heldout_qc_gain": 0.046940675350648,
        "oof_rsd_gap": 0.3040379470908168,
        "oof_d_ratio_gap": 0.28807890691420973,
        "runtime_seconds": 9.85431259998586,
        "eval_rsd": 0.07756842404299821,
        "method": "MetaNorm-rLOESS"
      }
    },
    {
      "method": "MetaNorm-rGAM",
      "eligible": true,
      "ineligibility_reason": null,
      "components": {
        "qc_performance": 0.5377627610467224,
        "heldout_qc_gain": 0.12383693023649246,
        "oof_consistency": 0.8147237939969405,
        "sample_structure": 0.9298429336086411
      },
      "tie_break_values": {
        "oof_consistency": 0.8147237939969405,
        "heldout_qc_gain": 0.12383693023649246,
        "oof_rsd_gap": 0.19674722568264183,
        "oof_d_ratio_gap": 0.1738051863234775,
        "runtime_seconds": 36.484399900073186,
        "eval_rsd": 0.09700425766091847,
        "method": "MetaNorm-rGAM"
      }
    },
    {
      "method": "MetaNorm-tGAM",
      "eligible": true,
      "ineligibility_reason": null,
      "components": {
        "qc_performance": 0.5308719203839485,
        "heldout_qc_gain": 0.1269596201497865,
        "oof_consistency": 0.8257768001658875,
        "sample_structure": 0.9240250050924027
      },
      "tie_break_values": {
        "oof_consistency": 0.8257768001658875,
        "heldout_qc_gain": 0.1269596201497865,
        "oof_rsd_gap": 0.18477686499754556,
        "oof_d_ratio_gap": 0.16366953467067938,
        "runtime_seconds": 114.66727309999987,
        "eval_rsd": 0.09793555330972409,
        "method": "MetaNorm-tGAM"
      }
    },
    {
      "method": "Cubic spline correction",
      "eligible": true,
      "ineligibility_reason": null,
      "components": {
        "qc_performance": 0.4720799279252822,
        "heldout_qc_gain": 0.0947834225104124,
        "oof_consistency": 0.8239687642380007,
        "sample_structure": 0.8813669184741495
      },
      "tie_break_values": {
        "oof_consistency": 0.8239687642380007,
        "heldout_qc_gain": 0.0947834225104124,
        "oof_rsd_gap": 0.1856757284487488,
        "oof_d_ratio_gap": 0.16638674307524984,
        "runtime_seconds": 2.516836400027387,
        "eval_rsd": 0.11011299118160983,
        "method": "Cubic spline correction"
      }
    },
    {
      "method": "QC-SVR",
      "eligible": true,
      "ineligibility_reason": null,
      "components": {
        "qc_performance": 0.5335249588222165,
        "heldout_qc_gain": 0.05047896170921577,
        "oof_consistency": 0.8784690748948896,
        "sample_structure": 0.9288843457240218
      },
      "tie_break_values": {
        "oof_consistency": 0.8784690748948896,
        "heldout_qc_gain": 0.05047896170921577,
        "oof_rsd_gap": 0.12463453013900591,
        "oof_d_ratio_gap": 0.11842732007121495,
        "runtime_seconds": 4.354099699994549,
        "eval_rsd": 0.09518857739250296,
        "method": "QC-SVR"
      }
    },
    {
      "method": "TIGER",
      "eligible": true,
      "ineligibility_reason": null,
      "components": {
        "qc_performance": 0.7149317271175938,
        "heldout_qc_gain": 0.21074018475732703,
        "oof_consistency": 0.669542268917106,
        "sample_structure": 0.9179247243087867
      },
      "tie_break_values": {
        "oof_consistency": 0.669542268917106,
        "heldout_qc_gain": 0.21074018475732703,
        "oof_rsd_gap": 0.3406492898493933,
        "oof_d_ratio_gap": 0.32026617231639476,
        "runtime_seconds": 166.54988850001246,
        "eval_rsd": 0.05489639418536975,
        "method": "TIGER"
      }
    },
    {
      "method": "QC-RFSC",
      "eligible": true,
      "ineligibility_reason": null,
      "components": {
        "qc_performance": 0.6357159658915847,
        "heldout_qc_gain": 0.0401089778305882,
        "oof_consistency": 0.764549057857892,
        "sample_structure": 0.9301653901564675
      },
      "tie_break_values": {
        "oof_consistency": 0.764549057857892,
        "heldout_qc_gain": 0.0401089778305882,
        "oof_rsd_gap": 0.24076178045902283,
        "oof_d_ratio_gap": 0.2301401038251934,
        "runtime_seconds": 11.19317390001379,
        "eval_rsd": 0.07077866388611896,
        "method": "QC-RFSC"
      }
    },
    {
      "method": "QC-RSC",
      "eligible": true,
      "ineligibility_reason": null,
      "components": {
        "qc_performance": 0.6920733359401018,
        "heldout_qc_gain": 0.12780156454497069,
        "oof_consistency": 0.5678468775199519,
        "sample_structure": 0.8913455401103143
      },
      "tie_break_values": {
        "oof_consistency": 0.5678468775199519,
        "heldout_qc_gain": 0.12780156454497069,
        "oof_rsd_gap": 0.44849638028049554,
        "oof_d_ratio_gap": 0.4158098646796008,
        "runtime_seconds": 3.7485366000328213,
        "eval_rsd": 0.05879860262436304,
        "method": "QC-RSC"
      }
    }
  ],
  "metadata": {
    "qc_support_policy": {
      "min_qc_for_correction": 4,
      "min_qc_for_oof": 5,
      "min_distinct_orders": 4,
      "min_qc_for_metric": 3,
      "min_subject_for_d_ratio": 3
    },
    "failed_candidates": [],
    "evaluation_basis": "Full QC metrics plus fold-held-out QC gain and paired OOF consistency",
    "heldout_qc_gain_basis": "raw-to-heldout QC-RSD improvement within each feature-Batch-fold",
    "heldout_qc_gain_support_shared_across_candidates": true
  }
}''')
