# Data

- `raw/` holds original downloads, untouched. Large or restricted files are git-ignored, so the links below are how to get them.
- `processed/` holds cleaned data that the notebooks produce.

## Files the code expects

| File | Notes |
|---|---|
| `raw/dataset_feeder.xlsx` | Compiled workbook. Each dataset is a named Excel table, read by `src/data_loading.py` |
| `raw/local production.csv` | SingStat M890721 download, unedited |

Running `python -m src.pipeline` writes `final_percentage.csv`, `consumption.csv` and `veg_local_prod.csv` to `processed/`.

All data is publicly available.

<!-- Once your files are uploaded, add the file name next to each source, e.g. `raw/land_area.csv` -->

## Sources

### Food production, consumption and trade

| Dataset | Source | Used for |
|---|---|---|
| *Singapore Food Statistics 2024* (series covers 2021–2024) | [SFA](https://www.sfa.gov.sg/docs/default-source/publication/sg-food-statistics/singapore-food-statistics-2024.pdf) | Local production, imports, consumption |
| Local production | [SingStat M890721](https://tablebuilder.singstat.gov.sg/table/TS/M890721) | Local production series |
| Egg exports (HS 040721, hen shell eggs) | [UN Comtrade](https://comtradeplus.un.org/TradeFlow?Frequency=A&Flows=X&CommodityCodes=040721&Partners=0&Reporters=702&period=recent&AggregateBy=none&BreakdownMode=plus) | Egg exports |
| Seafood export volume | [Statista](https://www.statista.com/statistics/886202/singapore-export-of-seafood/) | Seafood exports |

### Land

| Dataset | Source | Used for |
|---|---|---|
| Land area (as at December) | [SingStat M890151](https://tablebuilder.singstat.gov.sg/table/TS/M890151), [data.gov.sg](https://data.gov.sg/datasets/d_d5472d7368d6547892138f779872bbff/view) | Total land area forecast |
| Land area targets | [SG101](https://www.sg101.gov.sg/environment/case-studies/sand/) | Context for the land forecast |
| Agricultural land (% of land area) | [World Bank](https://data.worldbank.org/indicator/AG.LND.AGRI.ZS?locations=SG) | Share of land for farming |
| Agricultural land (km²) | [World Bank](https://data.worldbank.org/indicator/AG.LND.AGRI.K2?locations=SG) | Share of land for farming |
| 2025 land tender at Lim Chu Kang and Sungei Tengah | [SFA](https://www.sfa.gov.sg/news-publications/newsroom/2025/award-of-tender-for-3-land-parcels-for-vegetable-or-food-fish-farming-at-lim-chu-kang-and-sungei-tengah) | Land and rent |
| 2021 HDB rooftop urban farming tender | [SFA & HDB](https://www.sfa.gov.sg/docs/default-source/newsroom/2021/joint-sfa-hdb-media-release-award-of-tender-for-the-rental-of-7-hdb-mscp-rooftop-sites-for-urban-farming3ba2dad2500d4c8482acba2c11cbef3f.pdf) | Farm rent |

### Farms

| Dataset | Source | Used for |
|---|---|---|
| Types of farms in Singapore | [SFA](https://www.sfa.gov.sg/farming/farm-land-sea-space/types-of-farms-in-singapore) | Farm categories |
| Licensed land-based farms (2024) | [SFA](https://www.sfa.gov.sg/docs/default-source/food-farming/licenced-land-based-farms.pdf) | Number of farms |
| Licensed land-based farms (2025) | [SFA](https://www.sfa.gov.sg/docs/default-source/food-farming/licensed-land-based-farms.pdf) | Number of farms |
| Licensed sea-based farms (2025) | [SFA](https://www.sfa.gov.sg/docs/default-source/food-farming/licensed-sea-based-farms.pdf) | Number of farms |
| Average vegetable farm size (2021) | [SFA](https://www.sfa.gov.sg/food-for-thought/article/detail/singapore-food-security-despite-the-odds) | Context (not a model input) |
| Average fish farm size (2020) | [TODAY](https://www.todayonline.com/singapore/390-ha-land-lim-chu-kang-be-redeveloped-high-tech-agri-food-cluster-support-local-food) | Context (not a model input) |
| Egg farm sizes | [Chew's](https://www.chewsegg.com/about), [N&N (The Straits Times)](https://www.straitstimes.com/singapore/agritech-farmers-in-singapore-vertical-vegetable-farms-smart-fisheries-local-eggs), [Seng Choon (CNA)](https://www.channelnewsasia.com/cna-insider/insider/inside-high-tech-operation-singapore-largest-egg-farm-seng-choon-897076) | Context (not a model input) |
| Temporary Occupation Licence and minimum productivity level | [SFA circular](https://www.sfa.gov.sg/news-publications/circulars-and-notices/circulars/2025/temporary-occupation-licence-tol-minimum-productivity-level-mpl), [CNA](https://www.channelnewsasia.com/singapore/more-land-sea-spaces-longer-leases-farming-food-security-2544781), [The Straits Times](https://www.straitstimes.com/singapore/politics/existing-fish-farms-will-have-to-pay-for-use-of-sea-spaces-from-2023) | Land and sea-space costs |
| Challenges in urban farming | [IGPI (2021)](https://www.igpi.com.sg/wp-content/uploads/2021/11/IGPI-Farming-in-Urban-Singapore-Nov-2021.pdf) | Context for costs |
| Government grants to farms (R&D and operations) | Compiled by hand from public announcements | Context only (committed budget per year); not a model input |
| Farm project investment and capacity (sheet `funding`) | News reports on individual farms (links in the sheet) | Investment per tonne of new capacity |

### Costs

| Dataset | Source | Used for |
|---|---|---|
| Unit labour cost index | [SingStat M183761](https://tablebuilder.singstat.gov.sg/table/TS/M183761) | Manpower costs |
| Inflation (average CPI) | [IMF](https://www.imf.org/external/datamapper/PCPIPCH@WEO/SGP) | Inflation adjustment |
| Electricity tariffs | [SP Group](https://www.spgroup.com.sg/our-services/utilities/tariff-information), [data.gov.sg](https://data.gov.sg/datasets/d_61eac3cdb086814af485dcc682b75ae9/view) | Energy costs |
| Transmission service rate schedule (from 1 April 2023) | [SP Group](https://www.spgroup.com.sg/dam/jcr:6b2a4adc-112f-4e45-af14-6aa7dc90e9f9/%5BInfo%5D%20TransmissionServiceRateSchedule%20%28effective%201%20April%202023%29_r1.pdf) | Electricity tariff category |
| Energy use by food category | [Ecosperity (2019)](https://www.ecosperity.sg/content/dam/ecosperity-aem/en/reports/Environmental-Impact-of-Key-Food-Items-in-Singapore_Oct2019.pdf) | Energy costs |

### Food waste

| Dataset | Source | Used for |
|---|---|---|
| Total food waste | [NEA](https://www.nea.gov.sg/our-services/waste-management/3r-programmes-and-resources/food-waste-management) | Food waste |
| Food waste and food loss in Singapore | [Best in Singapore](https://www.bestinsingapore.co/food-wastage-statistics-singapore/), [NUS Economics Society](https://nuseconomicssociety.com/marketmatters/2025/5/19/the-hidden-costs-of-food-waste-in-singapore) | Food waste by category |
| Global food waste by food type | [Too Good To Go](https://www.toogoodtogo.com/en-us/about-food-waste), [Be The Story](https://www.be-the-story.com/en/food-waste/food-waste-what-are-the-most-wasted-foods/) | Food waste by category |

### Policy targets

| Dataset | Source | Used for |
|---|---|---|
| Revised 2035 targets and definitions | [Minister Grace Fu's speech (SFA, 2025)](https://www.sfa.gov.sg/news-publications/newsroom/2025/Asia-Pacific-Agri-Food-Innovation-Summit-Grace-Fu-Speech), [CNA](https://www.channelnewsasia.com/singapore/30-30-food-sustainability-goal-replace-fibre-protein-5441756), [The Straits Times](https://www.straitstimes.com/singapore/environment/singapores-30-by-30-farming-goal-pushed-back-to-2035-with-revised-targets-for-fibre-and-protein) | Target values, what counts as fibre and protein |

## Notes

- **Fibre:** fresh leafy and fruited vegetables, bean sprouts and mushrooms. *Singapore Food Statistics* doesn't split these out, so its combined vegetable category (fresh and chilled) is used for all four.
- **Protein:** hen shell eggs and seafood (fish and crustaceans). Production data combines live and chilled seafood, so both are included.
- **Vegetable exports:** export data groups vegetables and fruits together. Vegetable exports are estimated using the historical share of vegetables in combined vegetable-and-fruit imports.
- **Food waste by category:** each category's share of total food waste is fixed at its 2019 level.
- **Government grants:** listed by hand as announced (committed) budgets, not actual spending, with each grant's value spread evenly over the years it runs. Shown for context only; funding is not an input to any forecast.
- **Short series:** farm counts start in 2019 and egg exports have only 5 data points.
