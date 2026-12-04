# WHO catalogue provenance

Pinned GARC extracts (H37Rv / NC_000962.3) from
[oxfordmmm/tuberculosis_amr_catalogues](https://github.com/oxfordmmm/tuberculosis_amr_catalogues).

| Edition | Catalogue ID | File | SHA-256 |
|---|---|---|---|
| 2021 1st | WHO-UCN-GTB-PCI-2021.7 v1.2 | `raw/WHO-2021_v1.2_GARC1_RFUS.csv` | `1bb595e1bad81851a87e9a2acc1bc78541eef5081bc2518ebdad5ab0de614b0f` |
| 2023 2nd | WHO-UCN-TB-2023.5 v2.1 | `raw/WHO-2023_v2.1_GARC1_RFUS.csv` | `1f756526c44ca233bbf982d9e81521d6eb3509c9aa0efe1b43da1d2c21d6d440` |

Normalized AA-substitution tables (protein `gene@X123Y` only):
- `who_2021_mutations.csv`
- `who_2023_mutations_from_garc.csv` (parity extract; repo also has pre-existing `who_2023_mutations.csv`)

Official sources:
- 2021: https://www.who.int/publications/i/item/9789240028173
- 2021 paper: https://doi.org/10.1016/S2666-5247(21)00301-3
- 2023: https://www.who.int/publications/i/item/9789240082410

Numbering: GARC catalogues are already on NC_000962.3 (H37Rv). gyrB N499D (not N538D); rpoB S450L (not S531L).
