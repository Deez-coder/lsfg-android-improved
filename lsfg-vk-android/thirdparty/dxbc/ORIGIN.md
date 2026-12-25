DXVK 2.6.2 DXBC to SPIR-V translator (zlib licence, see LICENSE.md), standalone adaptation taken from
https://github.com/AreChen/LSFG4-VK commit a99dd2f, third_party/dxbc. Replaces the vanished PancakeTAS/dxbc.
Compared with doitsujin/dxvk v2.6.2: decoder, analysis and defs identical; compiler and module differ
only in the SPIR-V target version, optional FP16 dot products and returning raw SPIR-V.
