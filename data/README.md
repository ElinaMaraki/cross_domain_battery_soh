# Data used by these two experiments

This project includes independent local copies of the inputs read by the preserved pipeline:

- `metadata.csv`: complete NASA cycle metadata, including discharge capacities and battery/test identifiers.
- `raw/*.csv`: the 2,815 charge files referenced by metadata rows with `type == charge`.
- `Oxford_Battery_Degradation_Dataset_1.mat`: the original eight-cell Oxford data file.

Preprocessing derives NASA SOH from the discharge capacities in metadata. It integrates NASA charge current over time and samples relative charge at the shared 3.5–4.0 V grid in 0.01 V steps. Oxford uses its recorded charge data and earliest-cycle capacity reference. The common input shape is `[N, 1, 51]`.

The cleaned pipeline retains 2,261 NASA source rows from 31 batteries and 519 Oxford rows from eight cells. NASA source rows split into 1,507 training and 754 validation samples with split seed 42.

Raw NASA discharge and impedance time-series files are omitted because neither retained experiment reads them. Other spreadsheets and unrelated prepared datasets are omitted. Do not replace the included data with a different dataset revision while expecting the same sample membership or stored result values.

Place these inputs at the paths above before running training or evaluation. The NASA raw CSVs and Oxford MAT file are excluded from ordinary Git tracking; include them separately when sharing the project.
