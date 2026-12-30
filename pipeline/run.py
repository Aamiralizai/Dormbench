"""Check published DormBench tables offline in an isolated working directory."""
import argparse
import csv
import gzip
import xml.etree.ElementTree as ET
import zipfile
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CHECKS = {
    "Benchmark/check_benchmark.py": (),
    "Thresholds/check_selection.py": (),
    "Thresholds/check.py": (),
    "Transfer/check.py": (),
    "Code/check_families.py": (),
    "Spatial/check.py": ("workbook",),
    "Harmonized/check_harmonized.py": ("workbook",),
    "Matched/check_matched.py": ("workbook",),
    "Edinburgh/check.py": ("workbook",),
    "Upper_tail/check_upper.py": ("workbook",),
    "Cohorts/check_cohorts.py": ("workbook",),
    "Survival/check_survival.py": ("workbook",),
    "Bulk/check_bulk.py": ("workbook",),
    "Cutoffs/check_decisions.py": (),
    "Code/check_appendix.py": ("workbook",),
    "Example/example.py": ("--check",),
    "Code/check_sensitivity.py": (),
    "Code/check_results.py": ("workbook", "out"),
    "Code/check_extensions.py": ("workbook", "out"),
    "Code/check_recovery.py": ("workbook",),
}


# Sheet, fixed output path, data rows, columns and SHA-256 of the cell grid.
INPUTS = {
    'S47': ('Tables/S47_usable_contrasts.tsv', 57, 58, '8fe7684d10855f2e9bb92ceb39ddcca0a3180b84136362312d025a37253df2e2'),
    'S48': ('Tables/S48_family_effects.tsv', 10, 9, '9eb84590a0997e1785acf507847e39242e78cf0404ab55919d89b02b2725c0b2'),
    'S49': ('Tables/S49_transfer_summary.tsv', 24, 10, '511b0681e85cc5d7886b2a04b3d1b0f03c8dcb97674edc367c16e697203b7826'),
    'S50': ('Tables/S50_source_concordance.tsv', 16, 7, '1476740aabd7184d4b13272f574106ae8a2d60828befed5fa4022be58c376600'),
    'S51': ('Tables/S51_external_contrasts.tsv', 285, 11, 'e8ca40d77098b77b1281b5fdbc86265adc9e7f3f8462fe2f27569efd7bae6086'),
    'S52': ('Tables/S52_atlas_summary.tsv', 3060, 12, '4a3a174f989a6f24feeba705c2889a612835f8c7aa9360c53711df63c0e11465'),
    'S53': ('Tables/S53_paired_microdissection.tsv', 16, 11, '819662be54e146d29fef7ca6d2a7f9ceb3b4f7e53238a543d4353a92b89cb1a9'),
    'S54': ('Tables/S54_endocrine_summary.tsv', 225, 8, 'e7667907cde13c2114cbd977feb7c42b1f5e79716284dffb93ca51ab0b8bb86b'),
    'S55': ('Tables/S55_source_summary.tsv', 8, 6, 'c6410d65f49f5548cc0415dfdaa53fb373ea96dd29d89f09d22e1baf08509b5a'),
    'S56': ('Tables/S56_external_donors.tsv', 1540, 12, 'b3b1d72c69f4bcbf77c31c85ad0e5eff87a8876eda8a0cf98258d9dfb2e9b26e'),
    'S57': ('Tables/S57_external_summary.tsv', 54, 29, '2b42f2a76cc07ea1a5a7e6968ddc2a8b7edc71f9eae8fb6822afdb55068fcbeb'),
    'S58': ('Tables/S58_model_summary.tsv', 84, 14, '841bdef8390442cfa070e96c53b9f9754a82fde724f226eda9b5337a382ee807'),
    'S59': ('Tables/S59_patient_deltas.tsv', 119, 24, '783e6d668e787b228f48d6b12f75293f57b709f785b68276dfb0dd5a9f809cc8'),
    'S60': ('Tables/S60_patient_summary.tsv', 48, 14, '5134ef420f0e533a444f4b654728f0f5582629443a68f776a1a2d4f12fe7bf90'),
    'S61': ('Tables/S61_development_classes.tsv', 1550, 10, 'a601b300972cb4424d00025ead6114a489f5675e8bbd42a2a6c8ff271a642133'),
    'S62': ('Tables/S62_coverage.tsv', 280, 6, 'fdd53d7f641d2c93df886baf5e099a47368d5626e0274010870e273a8469b9de'),
    'S63': ('Tables/S63_sample_scores.tsv', 358, 16, '981336538b4485cd33c5479ea74eef802f5b7e75798e22bbd7eb975145ff7541'),
    'S64': ('Tables/S64_block_effects.tsv', 150, 16, '10350145c6f220a49dcef98ca880801ed57129a3550206479a083375abf1a362'),
    'S65': ('Tables/S65_mouse_effects.tsv', 390, 11, '09fecb3bf2f1e65741590fb37ce6055aa9a82f06fa11fb96cb49d2992939387b'),
    'S66': ('Tables/S66_human_effects.tsv', 273, 9, '489f1d52a78c3eb0c45202ea01cba860d87252db5030fb6c4ee912fe2021c3ec'),
    'S67': ('Tables/S67_specificity.tsv', 156, 13, 'a573a08a431861a258f4bcd7f972cf76e9bf4f616413f413cd91da85c6568769'),
    'S68': ('Tables/S68_arm_enrichment.tsv', 61, 10, 'ca44b0669c9a1eaa31e8c867e0ea0cfc0e3a9c562481aca0717ff2c3cbbdc95f'),
    'S69': ('Tables/S69_disjoint_programs.tsv', 437, 23, 'c2a8a0c1bf4506c282f0ca90c35574aa6856fdbc9528aed8f08c5622ccacd8b5'),
    'S70': ('Tables/S70_gene_audit.tsv', 227, 16, '3d80a5332861638f5a30043240bbe4cf989b25052f7c6eee8c1d729845d9e4a1'),
    'S71': ('Tables/S71_earlier_doxo_check.tsv', 5, 7, '2e8b2f6c2fa7ef3979464028fcdda63dfc1d0bd8cfe61a23f5f665f72eda369c'),
    'S72': ('Tables/S72_mouse_run_audit.tsv', 60, 14, 'b561a25715433bfe162913257405eca345e7081b43b86ee805544a4f6490b985'),
    'S73': ('Tables/S73_alternative_samples.tsv', 36, 10, 'd51164bec275779f54d9d1ec1761eb942b0d39ab9646d04861800ed499524335'),
    'S74': ('Tables/S74_lineage_summary.tsv', 6, 9, '86c00856addcfba7de1a0f35a699c7462d4ce82a0520a0bb4a7c01f8de39e012'),
    'S75': ('Tables/S75_reference_transfer.tsv', 6, 7, '2d6646e932d30409009acf98035845f91b0ae2682f12a550a3d5144cf469f4fa'),
    'S76': ('Tables/S76_random_arm_subsets.tsv', 5000, 6, 'ed662923928938959451a9b4be7114852b5113cbbbd29f1a196711bc46593048'),
    'S77': ('Tables/S77_development_map.tsv', 12, 8, 'dde697ce8194a265a9d414f2d7627d2d93000fb2889492a59ec65c997811ee58'),
    'S78': ('Tables/S78_Global_labels.tsv', 224, 5, '3c913744e2c1889d968b70da7e3907dfa48114d716ce6c5b4aff3ac23bf1498d'),
    'S79': ('Tables/S79_S42c.tsv', 152, 8, '37ed9fa423fcd1ccbc47609473007913d9af04f80f53e6d5d4478b5b178b2dcf'),
    'S80': ('Tables/S80_earlier_comparisons.tsv', 7, 15, '5bc9b14aa53bc00640ee26b04865b64a2f1f47f56628183795da43eb7b73f042'),
    'S81': ('Tables/S81_candidate_shared_check.tsv', 1, 6, 'c3d1522b2d8ddede101c87e070897cc61b5e89ef29bfa57900cfa26c70b7fcda'),
    'S82': ('Tables/S82_reference_overlap.tsv', 6, 4, '1e3ad8b85be94310bb2843b219b7208de084f81240d6ac727d0fc96b832fef2c'),
    'S83': ('Tables/S83_mouse_sensitivity.tsv', 21, 5, '7a7ca91c24ca9fdaa70fbc1674009b5c2f752f373598439692e1c899da6094fd'),
    'S84': ('Tables/S84_ordering.tsv', 72, 18, '63afdba2eee578201a4b19e67de39c20702ab03a3d502c92a0b1e88a47e69720'),
    'S85': ('Tables/S85_transitions.tsv', 192, 12, 'cc54a97715d93b87a45132075747d0592833cb1f6e64d28ae75a5cb054d4e653'),
    'S86': ('Tables/S86_calibration.tsv', 140, 15, 'a1843e109751498075717b9a1e8d2338dedc07adde6d31650c39c5b2dfe01b6a'),
    'S87': ('Tables/S87_fractions.tsv', 24, 10, '5003f77af377bbab8cee02d9ff13cffde99192708ccfebea7fb36cedd2457391'),
    'S88': ('Tables/S88_contrasts.tsv', 57, 13, '24d6e61d84c9e76ea0090f2dda4b8009e48471d2706db776fde621738e3c388d'),
    'S89': ('Tables/S89_arms.tsv', 6, 13, '67c5f83f5626670900e12a46d0ce7bf6527f589baa170948bdc65b24416202f6'),
    'S90': ('Tables/S90_blocks.tsv', 10, 11, 'e8ca9464c02a56f6a03811107b034f8316f8782843106bae8d4524c95eccde8b'),
    'S91': ('Tables/S91_fractions_crossed.tsv', 24, 17, 'fd2d71e635e6bcbf49c2c8c8870eb6bb23a086756f0aef61162cd1fd3c25c925'),
    'S92': ('Tables/S92_one_per_series.tsv', 1, 10, '339cba307c1adfbd56a271153ca81d54897bfe918ee2f8049ca1063636f102fa'),
    'S93': ('Tables/S93_coverage.tsv', 22, 10, '0aeeefef76555d376eef25b39bf62a5f6e3969b2216b47d9444a67e92c24f16e'),
    'S94': ('Tables/S94_transfer.tsv', 468, 15, '3fc3c22a037dd2eb2996dd7faa1f00d9c73c8e107bcc1d322dbacfa71799b89f'),
    'S95': ('Tables/S95_criteria.tsv', 162, 8, '872b226154b69672f598d91ddede18ddc952f7bc5f5cc8208dd38ed372308f2c'),
    'S96': ('Tables/S96_paired_ordering.tsv', 16, 16, '5b97154ac93f28d5c10151562e3695d7dbefa7d232b17dc88587ae0b34694daa'),
    'S97': ('Tables/S97_joint_omission.tsv', 1120, 12, '0a23654589433a526d528d5003d0fb99cf27b47e37aa5771461d3a6c0b1c753b'),
    'S98': ('Tables/S98_study_weights.tsv', 60, 10, 'be2e2cc88cbc1383902b11c4ce1d4304a858b70e54ba666f47252750f7c730c2'),
    'S99': ('Tables/S99_composition.tsv', 18, 10, '5f5b2918c3e2cb47925e64ecc9ee724eceb768d111e5306950d686b96d0ecd35'),
    'S100': ('Tables/S100_donor_uncertainty.tsv', 20, 19, '7f7611a97f9ec3c0636794e9caadddca2a64dedd5e8b463c0551bfa0682a2739'),
    'S101': ('Tables/S101_gene_overlap.tsv', 2, 7, '9d6263e15f6a95aa81fa0d7669bc4c9c236f2f6154d54b8c1008cb68cd2ab7eb'),
    'S102': ('Tables/S102_marker_panels.tsv', 40, 13, '9578b4b19b2e098a9d5dfb06656f94c443c45e7e9f51e37c16f539ebfed3a297'),
    'S103': ('Tables/S103_fraction_influence.tsv', 72, 9, '5b37bbb29d2fdb4ef2272f2a04fddc4fa9fa5106107af5ae88bee932abb11aa6'),
    'S104': ('Tables/S104_paired_outcomes.tsv', 20, 12, 'f9f7d9d3ccb5303d69f92b8d0c2c38337bdb9acbade41c2ce4b30d86e686e6d7'),
    'D001': ('Benchmark/common.tsv.gz', 182, 12, '376a91eeae416df7871d408d63d19e7e9324b8b7f2d00501c06fce3c7eb9f210'),
    'D002': ('Benchmark/components.tsv.gz', 7098, 19, '40aa4bbb6a233c5cf5fd2433fe9a5922fdb259e7e02c131a9316a7f753ed671f'),
    'D003': ('Benchmark/coverage.tsv.gz', 22616, 5, '1123864f325778ba47a7a57d61e6f550534f71e51e70b03f6c030a8ced6b75f8'),
    'D004': ('Benchmark/parameters.tsv.gz', 13, 13, '100e3188aa4ef29e4c1c012f41345da1c941837d213cf78f0b8129eb5fcb3551'),
    'D005': ('Bulk/output/S10.tsv', 84, 9, '5626e120fdcc072271c47e44fdb707ff9885d0c449a3ed3cc7894fd647ca76b5'),
    'D006': ('Bulk/output/S11.tsv', 84, 11, '33bf7802f1e4c21a0f03686538e0d14819fdfc9838b0bdf938c6c580cf059274'),
    'D007': ('Bulk/output/S12.tsv', 96, 8, '342dd7e948089e6b60039acb5b04a635e6c15f3e0bd857eb688f0862653038a7'),
    'D008': ('Bulk/output/S9.tsv', 96, 7, '3f959e786b673c0fa9eece3baea79042c082f4a534402f3dc018931725184864'),
    'D009': ('Bulk/output/SCANB_mapping.tsv', 3409, 6, '43009736f679e4c366a6ad36f8861236f958a7311646428b31d83da66b86c012'),
    'D010': ('Bulk/output/Sensitivity.tsv', 112, 10, 'e4c79740788bb3463edf2f0d53c9aa98047269f98c77df5ee309171946f91923'),
    'D011': ('Bulk/output/Summary.tsv', 7, 8, '07f7fba7990ea9952cd1ca59b6e811a6e2e61ab94fcd08302355b290445a0bfd'),
    'D012': ('Bulk/output/common_genes.tsv', 13589, 1, '71150d399129f61b25b923d74cc40b7cbd81fa20a1c7e31bffc4370abc4b29ab'),
    'D013': ('Bulk/signature_panel.csv', 30655, 6, '14a843ae88c777727ff3ff2aa1aca4a1445bade7dda409dd9757fc8ee04945fa'),
    'D014': ('Code/Phases/DormBench_Phase06/config/frozen_atlases.json', 44, 1, 'cf337ef1c53d89fd26efa055748cba68fe33773111083883ef6f3f1afe0ac4e5'),
    'D015': ('Code/Phases/DormBench_Phase06/config/sources.tsv', 22, 3, 'f7ee3b15fa1b1c0ece63686169ad9d46f21f6354f1048ec5ddb17b17fea891b1'),
    'D016': ('Code/Phases/DormBench_Phase07/config/sources.tsv', 20, 3, 'd93dbe1e5be3c4fb2a1760da65b2c9a940467b4942ac267382c98343c53db1fe'),
    'D017': ('Cohorts/S16_arms.tsv', 16, 2, 'bdc75066b0fac35d836f42ca568cd4a62b53c81ebbd7a8c675a1e734257f3568'),
    'D018': ('Cohorts/output/S16.tsv', 16, 8, '348adb9a7bc5f12c961bef4942826cf53ca1eeb97df217f49de6e75f9d1c13b6'),
    'D019': ('Cohorts/output/S28.tsv', 2, 7, 'b973fa744d06d3b0579d98e6514c78b7beefd38f0475c2fe11ab8e63565e1690'),
    'D020': ('Cohorts/output/S28b.tsv', 2, 7, '092c51a46cea339a47881d00d18f0a40432f8cd6a9200591283ab09cc40a40e0'),
    'D021': ('Cohorts/output/sample_audit.tsv', 2, 7, '4b89ca22aca8fbe37294407a0572f05af46e63f0205fd7d2b689b7a22fc499d2'),
    'D022': ('Cohorts/output/sources.tsv', 28, 11, '6c7710a2ddd30f360df69a504b8c91df3b0ea5352acafdb7aa15d4c67923207e'),
    'D023': ('Cohorts/output/splits.tsv', 72, 7, 'a3b611ad6ae310b7cab8c60ac9e434931a26f801b893be4c1cedfd56e2d3abab'),
    'D024': ('Cutoffs/MCF7_cutoffs.tsv', 9, 3, '6ae31d45c0d7a115769b6aab3dc5c67ab4b28d64b9f8e10627b98a14bc2407fa'),
    'D025': ('Cutoffs/Matrix_cutoffs.tsv', 9, 3, '9d433719666b82803fb49758c409a9b4128257df52fd35c24823f120e605e1a0'),
    'D026': ('Cutoffs/libraries.tsv', 12, 3, '416019bf1a8e017275faa3e867772aec99e4a8990bd7f09835b261608dcd6d92'),
    'D027': ('Cutoffs/scores.tsv', 3288, 15, '13978d2a5f761e94a9909e1651b92f187cbabf58d5f5e068e9865aec76f0646d'),
    'D028': ('Edinburgh/output/S17.tsv', 96, 14, 'f2de2c1681eb1eac7464b6292de3e46ed8be5db13f1ea0c0f850c11ceecc6bde'),
    'D029': ('Edinburgh/output/S18.tsv', 87, 41, 'ff37569f9381ee26fcde9f9a48884625442b32d9b48a875b377b49003c18a6db'),
    'D030': ('Edinburgh/output/S29.tsv', 64, 9, 'f65d8987b30b66b19dae1b38df2bdcf752d60ebeccb82578da598c78eeb9f00c'),
    'D031': ('Edinburgh/output/S29b.tsv', 9, 11, '38d09a037154b0b1761cb6a355e0d69258da7db531212cb4bf2d5494cc236e18'),
    'D032': ('Edinburgh/output/coverage.tsv', 108, 5, '4c9b3f1d1b613cf7e68cbef9842c36cc0d405e8cdc3edd9e7175a6fdf5943440'),
    'D033': ('Edinburgh/output/linkage.tsv', 3, 6, '91b25cc1596d91f2ec971bbb967224b053b22122e910d9f7d2b038e522fc8910'),
    'D034': ('Edinburgh/output/sample_scores.tsv', 174, 39, '7848dcfef6253536792cc4ad8f3220b3dde740c2730e82880878500606933f09'),
    'D035': ('Figures/Replot/cells.csv.gz', 100064, 5, '441f707fe49c0d5d8ce3d55fa09b665ea0c83a6a264aa5b8a50a14f4b2a2f9b5'),
    'D036': ('Figures/Replot/meansTrue.csv', 11, 4, '9fc31fa62850d9e787641b646f6f09f2d0c0606572bbee3ea6f09c55b062c051'),
    'D037': ('Harmonized/input/compartment_means.tsv', 6995, 10, 'a3a8d3aac8f1fcb822e59b2bc5d263907ba09174c12a899c8f3bda94111abe83'),
    'D038': ('Harmonized/input/donors.tsv', 672, 6, '5eabf8c8350016c6d6350237ebcfd4a628940a032f4dc907dd6a594cb431fcfd'),
    'D039': ('Harmonized/output/S13.tsv', 10, 20, 'd9e25d93b7f1c66c48a99e2f9d0a50a0a68aad261c039e00acb645a11a42e4f9'),
    'D040': ('Harmonized/output/S14.tsv', 50, 5, 'a7e8acab183a9eb32f8e04efba3615b628fa55914059096f8758eae04013bf44'),
    'D041': ('Harmonized/output/S15.tsv', 260, 5, 'cdd122403ed80a06cc9842ad2768723772ec08a26f63ac8f804cce249f928b13'),
    'D042': ('Harmonized/output/S26b.tsv', 21, 13, 'f53689cd1a0f53c5dacd73f0b09a0ea309459a096e214705bea2e57982748ddb'),
    'D043': ('Harmonized/output/S4.tsv', 783, 10, '5cece17822d09094a3ef95862b765f1245e3ce1652babd3e1e52520848877fd4'),
    'D044': ('Harmonized/output/S5.tsv', 29, 13, 'd0b79533eeea3c0fe94beff48b61d5de9c0e424eab2a8012fcab678c8489011f'),
    'D045': ('Harmonized/output/bootstrap.tsv', 10000, 4, '4f633cb7059959d20e6611f1afe873600d67d008499ad6cb91682e4cfe73c904'),
    'D046': ('Matched/input/traditiom_expression.csv', 1550, 53, 'fbed993b517cb2239c9a411036decbcb5c729e1f123283be522653ce4dfd8d53'),
    'D047': ('Matched/output/S19.tsv', 8, 12, '797fa73069a3fcf18435e3bbd566dfd604ce4d09b1e08c6e40f60461aa390197'),
    'D048': ('Matched/output/S20.tsv', 32, 17, '12079bcdcf9bbe20a6af66772bc06671dfd8a53c09dddd0ade3e5e3efbfbe43e'),
    'D049': ('Matched/output/S22.tsv', 7, 11, 'fd0a9b47989ffc146a8eff29e9326ae00ab527422035e4cd9f53a5ca63277274'),
    'D050': ('Matched/output/S22b.tsv', 140, 16, '1700998055a312075fc82d6fc5e2041142dc3680d557742d9f03b8512b0fe362'),
    'D051': ('Matched/output/S35.tsv', 20, 15, '04e4400fe0cf384ed3eafd1a88b56987ea3e11c03bd22277286c00240a6f0b86'),
    'D052': ('Matched/output/S35b.tsv', 5, 14, 'de800d4f1e372b9c23b900870e63f0c50929896596c8116e0631fb5540d64a9a'),
    'D053': ('Matched/output/S7.tsv', 30, 11, 'a087c21ff1858742ae288bd558c0dafa265df1d326a283a5785a57a7a4a9ff89'),
    'D054': ('Matched/output/culture_diagnostic.tsv', 20, 4, '75d9856426648284c9639655965db3675ccb7c538f0f25a8b289a88d6fee4660'),
    'D055': ('Matched/output/held_out_scores.tsv', 35230, 5, '3d0d8eb4c55815f3e6937d764d522be7a4090a28232098979ce8ae8ce6218c97'),
    'D056': ('Matched/output/histone_values.tsv', 1280, 5, '9a30da6473b2d5496f53894e938896d42364a90c120eec8d6dd5016d326101c4'),
    'D057': ('Matched/output/weights.tsv', 4000, 7, 'ce21fc25b27099641c3ccf3154ad96c3fac388ab4a5f5b06e4f070d393b61e06'),
    'D058': ('Recovered/Run_records/results/wp2e_null_control.csv', 30, 13, '9a91b5629e207ce05c76b077fa91af8e2688fc2916d6e078ec441003382e8a22'),
    'D059': ('Recovered/Run_records/results/wp2n_module_null.csv', 32, 9, '52c490dba940ebc6dc02c693dd1c158fd3216cd0f898dde82aa1042568e4a0cc'),
    'D060': ('Recovered/docs/revision/confoundr_breast/enrichment.csv', 12, 9, 'bb80c117ac80d53e3505009a57d1bce89d7eddae24705bbf96e51cc2201dd3bf'),
    'D061': ('Recovered/docs/revision/confoundr_breast/paired_summary.csv', 16, 14, '6909a5d0f8b87e913767144e6a07c55e96cab3134ec9f7323f330046d38983e5'),
    'D062': ('Recovered/docs/revision/confoundr_breast/patient_scores.csv', 152, 8, '37ed9fa423fcd1ccbc47609473007913d9af04f80f53e6d5d4478b5b178b2dcf'),
    'D063': ('Recovered/docs/revision/cross_cancer/matched_null.csv', 6, 12, '1657a790eeae773c75ae87a1082a3830b9e966706c4f746a0c590f3ced5acbb4'),
    'D064': ('Recovered/docs/revision/cross_cancer/paired_effects.csv', 360, 10, 'a266ba6a4a3e960c37c7b7217b75fda38fc0d9d65902ddfdad50ebc3b8a7a5da'),
    'D065': ('Recovered/docs/revision/cross_cancer/summary.csv', 36, 15, 'c920f66c4f9a879ff96dc11c59a85a104fac7f2fb1d6782e78d996c970ef4447'),
    'D066': ('Recovered/docs/revision/disjoint_g2m.csv', 18, 6, 'b5189a608a006c118a83c3a349f4e46559414867fbc2e2be3927980d7b140c38'),
    'D067': ('Recovered/docs/revision/fixed_target/cross_cancer_summary.csv', 2, 8, '0942ffdaf1f26faee89bfb0de41f1af0ac42eed9b5f44d06d7cf2f6ed93a8a27'),
    'D068': ('Recovered/docs/revision/fixed_target/donor_correlations.csv', 90, 8, '149d5410e0910e4f51cd3322e323f685cb8b1d12af4b363b93e2e6f0efe648c0'),
    'D069': ('Recovered/docs/revision/fixed_target/paired_differences.csv', 9, 3, '28ea4f6f1bdd3a3c8f594b12b049f25529ff8e07457f804caf29b7e6fc169b81'),
    'D070': ('Recovered/docs/revision/fixed_target/paired_summary.csv', 2, 8, '943d0cee2f095e8660cdc239075aa087ea054dc55db27d96196d3db47bf7fcc2'),
    'D071': ('Recovered/docs/revision/fixed_target/refit_arms.csv', 5615, 5, '868b84c38f5925aa8840513ce8854b552fa4d04928f7b1840eb6dc4c7b972686'),
    'D072': ('Recovered/docs/revision/fixed_target/validation_pairs.csv', 24, 5, '5db33316cf388a4e239c8f260808e9c0a4f1ce0faae2a094fe6b7686f36dac2d'),
    'D073': ('Recovered/docs/revision/fixed_target/validation_summary.csv', 2, 8, '77c1a534c6691a8ee8f9bda66f331dd7d15e4169e74a4e231333246ff7ad749a'),
    'D074': ('Recovered/docs/revision/independent_fixed_target/paired_donors.csv', 48, 6, '04b1ff5cd69316eaecce503920bdd7d32941e05804983d83efd2c9d698263b48'),
    'D075': ('Recovered/docs/revision/independent_fixed_target/refit_arms.csv', 15984, 5, '713f583ee47de37a45ac0ba06db73d6bf211b151d72beaa713bb3e1518533059'),
    'D076': ('Recovered/docs/revision/independent_fixed_target/transfer_summary.csv', 4, 9, '00feea264680136e3e224867ba9d0d12950b162e134864d91a38744518533f92'),
    'D077': ('Recovered/docs/revision/reference_extension/secchia_phase_fractions.csv', 6, 7, '149ed59193fc9020eaa85ac5fab900a5676fddb641b3e732536a0789198f3470'),
    'D078': ('Recovered/docs/revision/reference_extension/secchia_recovery_vs_growing.csv', 1137, 3, '9c00ae0c03e90aeb91098f27aaf4b6443f9fc7bbfae06c1377a06bcb0f9930c6'),
    'D079': ('Recovered/docs/revision/reference_extension/secchia_recovery_vs_starved.csv', 3992, 3, 'fc32880b5f6aae51ef2eb57ed281ad74fa2b7f66a094f9f8d644c3563ee092b1'),
    'D080': ('Recovered/docs/revision/reference_extension/secchia_tested_genes.csv.gz', 12371, 8, '729f51e61bf57d04e35666820e591603d354f66f9dd03a57fcfb4ed8601824e2'),
    'D081': ('Recovered/docs/revision/reference_extension/secchia_transfer_donors.csv', 48, 6, 'b079205d194ba8dd4965463e2845a7641f54cc180f4a29b86cb216c91b2d9900'),
    'D082': ('Recovered/docs/revision/reference_extension/secchia_transfer_summary.csv', 4, 9, 'c395a7cd406b626ba80b409ce5739000b06f4ca3d5a56695349103f187c90ef0'),
    'D083': ('Recovered/docs/revision/scoring_benchmark/contrast_summary.csv', 48, 16, 'c64794968d5ba2c88b34a1cafcecd0857262c3a94bd7b3b63349dc12e5366676'),
    'D084': ('Recovered/docs/revision/scoring_benchmark/donor_contrasts.csv', 552, 15, '98d8c48f28112e6b15f775760a4be0354464c8acad0aa308f065092e132fd692'),
    'D085': ('Recovered/docs/revision/scoring_benchmark/paired_methods.csv', 72, 10, 'd65392c200fa82c5d6ff02523e01e1cbd6af3995ad058cc1b95e3ff856971729'),
    'D086': ('S2/G2M_comparators.tsv', 4, 7, '5a81215777a322de1266548d93bff0dbf3001f00fda3490ba79bd1a939dbc056'),
    'D087': ('S2/S2.tsv', 58, 13, '51d5a0632cd2ab5b37c87fac5fa7e0493467d4a10af80777496f1e0c68160435'),
    'D088': ('S2/compartments.tsv', 1080, 7, '085e895e9611bbe91c696fb74bfd691ca087c80c36efcf6356bb5fd53b80655a'),
    'D089': ('S2/moments.tsv', 120, 8, '1c0308b16f8e8b5fbd80d6bfe58ec627232dc318a21ff56685b9582699d3fb09'),
    'D090': ('S2/pairs.tsv', 174, 9, 'dea7b9d7978b384c0044dd091623f1cb180d5804878cb6cc4d40581e0125e58c'),
    'D091': ('S2/source.json', 23, 1, 'b9d6bec567b196196319d6928d04e02ecf4e19adb55ef75efe73646fde87c7d2'),
    'D092': ('Spatial/input/wp2f_gene_compartment_means.csv.gz', 14076, 10, '0671143e4b2fe8730c2e50066f1574c0d35f8b7eef8469df83fb3a78cfa30bbc'),
    'D093': ('Spatial/output/boxplots.tsv', 16, 8, '7a98ade2766626d54a113746263346f38dfe7ce4fcdcd1078b3f318a7267e6ff'),
    'D094': ('Spatial/output/inputs.json', 33, 1, 'ed3545e7ae62d8b1f0ee0539289c8f0bcabddcf68daceb8560491609fcbea0b5'),
    'D095': ('Spatial/output/labels.tsv', 39, 5, 'ecba7ddb873dddb92369976e142fec8c9d62cec88b067338f661ae5bc199c3fc'),
    'D096': ('Spatial/output/regional_sign.tsv', 2, 5, '755427a8c5ba311b6994cec68855ae064199a54b2b3b6ae3a90ea81e3bb0af43'),
    'D097': ('Spatial/output/sections.tsv', 48, 41, '4b2a77d36bdd68ec29c70dedf0184189ce81db580cd4b847abe19901d96d6dc7'),
    'D098': ('Survival/output/calibration.tsv', 120, 12, '7f5263ccc5593586542332f8737cc8df84dd479a3ebcd006901bdbb899eb8176'),
    'D099': ('Survival/output/coefficients.tsv', 116, 11, '650d2f2d149d6b33e41c8ab5cdac23f9192f635fa10ebbc3327a221bea3d0329'),
    'D100': ('Survival/output/comparisons.tsv', 56, 9, '5b43508f293f61c9c8226517acb07f6f320691c64a2a2d8e13982b2d27468a6f'),
    'D101': ('Survival/output/curves.tsv', 1891, 7, '0563da226f4ff50aa034de8d1a99b0049a8b7710e30c6ac9b1bb8d92bdefeafd'),
    'D102': ('Survival/output/diagnostics.tsv', 116, 8, '855cee172cea84cfd856baea754a2494dc7b3199ea081de00096eaabc715b507'),
    'D103': ('Survival/output/eligibility.tsv', 12, 9, '90983a48df1581b0ea351a25ae4c633c8a81f58e582300e94b431ef8d6a01ebf'),
    'D104': ('Survival/output/flow.tsv', 4, 13, '66e6b4bb54d289a149ce5e8d9d4372ecc2466e87b089ba543adb798b58bff67f'),
    'D105': ('Survival/output/horizons.tsv', 8, 7, '28a9b4335121e59a9bbe7d2225be13c588e5db781929856566cce13f1ad48a5d'),
    'D106': ('Survival/output/incidence.tsv', 8, 11, '893542dc88ad9675a04c3ad0f8f497d0ba772fa4f299d8598bd621e2f6a85a45'),
    'D107': ('Survival/output/models.tsv', 36, 14, '2cb899e14ac3faab5faad24566ffee282518a4c04c11b65d346fc0509bd47f8a'),
    'D108': ('Survival/output/other_death_models.tsv', 28, 7, '9cbed4e532d8c17462e7b56264a8d85aabcc08469a63a96c004e522edcd1fa26'),
    'D109': ('Survival/output/paired.tsv', 8, 6, '5ffee1efd3327ec25e914b77f3560ac377f738fdca96c24f42167b52bc49e198'),
    'D110': ('Survival/output/scales.tsv', 22, 5, 'b82da19750f661a95fd61d5c8123e72342beddc0616935815563144780e1b7b6'),
    'D111': ('Survival/output/stratified.tsv', 12, 9, 'c1fe8f2cea2e959c4b47e315a9ca8fe19ed2ab67831e59459d1d26d885832d1b'),
    'D112': ('Survival/output/windows.tsv', 6, 9, 'ac7920f53ea6a336dd134512696df7bfe9062cebd942d5f21583a47cae1f9573'),
    'D113': ('Tables/Index.tsv', 58, 5, '30b85e2a6072b75eb536c4af30a0396247e57407bc1b49651f35b4c9a2babfc6'),
    'D114': ('Tables/Study_register.tsv', 33, 6, '108b6ee44b6da424775f84d8a2fa7604fbcc9e686f1c050726742702df7b84d9'),
    'D115': ('Tables/model_folds.tsv', 3288, 15, 'c9460dca8fc18df83a4121ae0878668c112262a4985e7f12bb57f3470dcce216'),
    'D116': ('Tables/patient_scores.tsv', 82, 30, '13b79dd505de0cc908aa4ea6526384079cf95304f5489e403183c6a95aed7c90'),
    'D117': ('Tables/primary_decisions.tsv', 12, 17, '1352e07622859341a4220aceccb79f4f87cd05417df0de4e32d05b515100e98a'),
    'D118': ('Thresholds/calibration.tsv', 39, 5, '6de736b81484d5deb5de123da177b85774a55728228addac848bf1fd8bd4b72b'),
    'D119': ('Thresholds/design.tsv', 60, 3, 'bd382fe8aea38756d16fc00fbcbff5a8c5fdaec7f390cf982b4daf075c142f4b'),
    'D120': ('Thresholds/margins.tsv', 24, 13, 'c178283cfa00ec8ef95975c00b75f8bf7a49651d6dd37945f5bbf7fc9aa5f131'),
    'D121': ('Thresholds/markers.tsv', 1183, 6, '08d721fddb303acd04a0f3937d1da1e85d5c48d2300ced87e8b52bfd877d7cbc'),
    'D122': ('Thresholds/studies.tsv', 12, 5, 'a56c607ca96465c3df86a351973bd9075cfc7cbb5fa10fffb3e5cad6318f17d0'),
    'D123': ('Transfer/annotations.tsv', 5, 4, '14e0f014879f1ed1d7862ed980bea9111fe9185da990543c51c63cdfd01effbe'),
    'D124': ('Transfer/inputs.json', 9, 1, '940e7e44d69039973d613da7eaad6ffb13c4cc248e9b508c7bfbbc9f18026ae1'),
    'D125': ('Transfer/omissions.tsv', 54, 5, '7d6599e66da3a2ad0c4fb03fa19dcde59294471ae150579b70b684be27605a31'),
    'D126': ('Transfer/ranked_lists.tsv', 1400, 7, '1be66d7e5fa4c3b94c0e2e195653341a2f56390b246172715c9fb1976e28d915'),
    'D127': ('Upper_tail/input/scores.tsv.gz', 9133, 27, '61b15a613cac6ba17fbb1744f1e8dc848a66dbb9cfa2f0f022cfd61d68981086'),
    'D128': ('Upper_tail/output/S30.tsv', 36, 10, '3ee39e6e5a79c9bd15dcd7bbe5dba66dcdceffc11f3717e13ee3bacf7bc0948b'),
    'D129': ('Upper_tail/output/S31.tsv', 56, 11, 'fdbcf10b7d657626653eeeeab54634197a4fb3fb215b81ded9db264d22b6a648'),
    'D130': ('Upper_tail/output/S31b.tsv', 504, 13, '8a089ed18734656f6da09c116f6a949ecb56a57520f7ba51eb12cbca5d14db4a'),
    'D131': ('Upper_tail/output/S31c.tsv', 54, 4, '033f690437be283bf039ca6ce4e4b7d49dc28c1e0e4bc6c29068b76d7f9c39ca'),
    'D132': ('Upper_tail/output/S31d.tsv', 3, 3, '72c9a07139a98e5adab4df1ae5a74ac309d7cad83cd7f0265d9c0fce1be4ef9c'),
    'D133': ('Upper_tail/output/S31e.tsv', 27, 8, '2593bfd40764d83803f3f7325081fa029a4f47265774dfb68acd067224e4be99'),
    'D134': ('Upper_tail/output/compartments.tsv', 198, 8, '5ee2e1b2f7bf7b954a556529ba3ff2fbd883916438bf6082e2203093b1a85644'),
    'D135': ('Upper_tail/output/donor_comparisons.tsv', 1458, 5, '98e289e42d71b873396e566e95d8cc6ea5c306beb1a6d003e13c8f55824b7d9a'),
    'D136': ('Upper_tail/output/overlap.tsv', 81, 4, '2cb89b50fe4873cc4dc664775eae1e53a2b5b571b97882f5cb01f63ccf322436'),
    'D137': ('Upper_tail/output/paired.tsv', 120, 7, 'f394a447dc880116cc055ce49809bf6c71c81404186c616dae10ed607426e032'),
    'D138': ('Upper_tail/pathways.tsv', 14, 3, 'fdb393ffcf2f93914196e341e25c6733690cd4e59dd4274f7dba2eac645b2196'),
    'D139': ('Code/Phases/DormBench_Phase06/config/plan.md', 9, 1, 'a298f48e396a304b74ccdcebfef98835ff0e146cc6f52cb19dc16a3272d68125'),
}


def read_grid(stream, count, width):
    """Read the original cell tokens, including full-precision numeric values."""
    rows = []
    for _, row in ET.iterparse(stream, events=("end",)):
        if not row.tag.endswith("}row"):
            continue
        if int(row.attrib["r"]) >= 3:
            fields = [""] * width
            for cell in row:
                col = 0
                for letter in cell.attrib["r"]:
                    if not letter.isalpha():
                        break
                    col = col * 26 + ord(letter) - 64
                if not 1 <= col <= width or cell.find("{*}f") is not None:
                    raise ValueError("Unexpected workbook cell")
                fields[col - 1] = "".join(cell.itertext())
            rows.append(fields)
        row.clear()
    if len(rows) != count:
        raise ValueError("Unexpected number of rows")
    return rows


def stage(book, work):
    """Restore the fixed set of inputs from visible sheets. Only run local code."""
    with zipfile.ZipFile(book) as archive:
        root = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        files = {item.get("Id"): item.get("Target") for item in rels}
        rid = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        sheets = {s.get("name"): files[s.get(rid)] for s in root.find("{*}sheets")}
        for tab, (name, count, width, digest) in INPUTS.items():
            if tab not in sheets:
                raise SystemExit(f"Missing {tab}. Use the complete supplementary workbook.")
            path = sheets[tab]
            path = path.lstrip("/") if path.startswith("/") else "xl/" + path
            with archive.open(path) as stream:
                rows = read_grid(stream, count + 1, width)
            data = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
            if hashlib.sha256(data).hexdigest() != digest:
                raise SystemExit(f"Cell values differ in {tab}. Use the original workbook without resaving it.")
            target = work / name
            target.parent.mkdir(exist_ok=True, parents=True)
            if name.endswith((".json", ".md")):
                target.write_bytes(("\n".join(row[0] for row in rows[1:]) + "\n").encode())
                continue
            writer = gzip.open if name.endswith(".gz") else open
            with writer(target, "wt", encoding="utf-8", newline="") as out:
                delim = "," if ".csv" in name else "\t"
                csv.writer(out, delimiter=delim, lineterminator="\n").writerows(rows)
    for path in HERE.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".R", ".tsv", ".txt", ".md"}:
            continue
        target = work / path.relative_to(HERE)
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Original DormBench supplementary XLSX")
    parser.add_argument("out", type=Path, help="New directory for reports and logs")
    parser.add_argument("--keep-inputs", type=Path, help="Optional new folder for processed inputs and scripts")
    args = parser.parse_args()
    book, out = args.workbook.resolve(), args.out.resolve()
    keep = args.keep_inputs.resolve() if args.keep_inputs else None
    if not book.is_file() or not zipfile.is_zipfile(book):
        parser.error("Select the original supplementary XLSX.")
    for dest in (out, keep):
        if dest and (dest.exists() or HERE in dest.parents):
            parser.error("Use new folders outside the pipeline.")
    if keep and (out == keep or out in keep.parents or keep in out.parents):
        parser.error("Use separate folders for reports and inputs.")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONOPTIMIZE="0")
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory(prefix="dormbench-") as tmp:
        work = Path(tmp)
        stage(book, work)
        if keep:
            shutil.copytree(work, keep)
        out.mkdir(parents=True)
        values = {"workbook": str(book), "out": str(out)}
        for script, keys in CHECKS.items():
            print(f"Checking {script}", flush=True)
            command = [sys.executable, "-B", "-X", "utf8", script]
            command.extend(values.get(key, key) for key in keys)
            log = out / ("spatial.log" if script == "Spatial/check.py" else script.split("/")[0]+"_verify.log" if script in ("Thresholds/check.py","Transfer/check.py") else Path(script).stem + ".log")
            with log.open("wb") as stream:
                result = subprocess.run(command, cwd=work, env=env,
                                        stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f"Check failed. See {log}")
    report = {
        "workbook_sha256": hashlib.sha256(book.read_bytes()).hexdigest(),
        "input_grids_verified": len(INPUTS),
        "checks_passed": list(CHECKS),
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Passed all {len(CHECKS)} checks. Reports saved in {out}")


if __name__ == "__main__":
    main()
