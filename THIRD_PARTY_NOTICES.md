# Input provenance and attribution

The original experimental software is licensed under the MIT License in `LICENSE`.

The input sequences are fetched from the CertTA artifact at commit `db2e11be64fba04e4dad24a1eda8256d999f6ee5`. `input_manifest.json` records the exact source URLs, byte counts, and SHA-256 checksums. The upstream repository's license is preserved in `licenses/CertTA-MIT.txt`. Dataset inputs retain their respective upstream terms and attribution requirements.

CertTA: Jinzhu Yan, Zhuotao Liu, Yuyang Xie, Shiyu Liang, Lin Liu, and Ke Xu. “CertTA: Certified Robustness Made Practical for Learning-Based Traffic Analysis.” 34th USENIX Security Symposium, 2025, pp. 7349–7368. https://www.usenix.org/conference/usenixsecurity25/presentation/yan-jinzhu

CIRA-CIC-DoHBrw-2020: Mohammadreza MontazeriShatoori, Logan Davidson, Gurdip Kaur, and Arash Habibi Lashkari. “Detection of DoH Tunnels using Time-series Classification of Encrypted Traffic.” DASC/PiCom/CBDCom/CyberSciTech, 2020, pp. 63–70. https://doi.org/10.1109/DASC-PiCom-CBDCom-CyberSciTech49142.2020.00026

The Canadian Institute for Cybersecurity permits redistribution and reuse with attribution to the dataset paper and DoHMeter. Dataset documentation: https://www.unb.ca/cic/datasets/dohbrw-2020.html. DoHMeter: https://github.com/ahlashkari/DoHlyzer.

TII-SSRC-23: Dania Herzalla, Willian T. Lunardi, and Martin Andreoni. “TII-SSRC-23 Dataset: Typological Exploration of Diverse Traffic Patterns for Intrusion Detection.” IEEE Access, vol. 11, 2023, pp. 118577–118594. https://doi.org/10.1109/ACCESS.2023.3319213. Original dataset: https://www.kaggle.com/datasets/daniaherzalla/tii-ssrc-23.


This package vendors the unmodified CertTA certification sampler, confidence/radius functions and imported utilities from the same commit. `vendor/certta/UPSTREAM.json` records SHA-256 hashes; `SOURCE_VERIFICATION.json` records upstream verification. The license is retained in that directory. The adapters and experiment runners are original code.

The learned timing comparison is an explicitly adapted reimplementation informed by Y. Sharon, D. Berend, Y. Liu, A. Shabtai, and Y. Elovici, “TANTRA: Timing-Based Adversarial Network Traffic Reshaping Attack,” IEEE Transactions on Information Forensics and Security, vol. 17, pp. 3225–3237, 2022, DOI: 10.1109/TIFS.2022.3201377. This package does not redistribute TANTRA source code.
