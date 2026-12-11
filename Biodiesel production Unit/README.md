# Biodiesel Production Unit

A steady-state Aspen Plus V15 simulation of a continuous plant that makes biodiesel (fatty acid methyl esters, FAME) from a palm-type oil and methanol by alkali-catalysed transesterification.

## Results

| Indicator | Value |
|---|---|
| Oil feed | 1,050.0 kg/h |
| Fresh methanol | 127.1 kg/h |
| FAME product | 1,051.8 kg/h at 99.7 wt% ester |
| Glycerol by-product | 114.2 kg/h |
| One-pass conversion in the reactor | 96.4% |
| Overall methyl ester yield, with recycle | 99.7% |
| Methanol recovered and recycled | 94.0% of that entering the recovery column |
| Net heating / cooling | about 125 kW / 14 kW |
| Mass balance | closes to within rounding |

### Product quality against EN 14214

| Property | Simulated | Limit |
|---|---|---|
| Ester content | 99.7 wt% | at least 96.5 wt% |
| Methanol | 0.001 wt% | at most 0.20 wt% |
| Water | 284 mg/kg | at most 500 mg/kg |
| Monoglycerides | 0.27 wt% | at most 0.80 wt% |
| Di- and triglycerides | about 0 | at most 0.20 wt% each |
| Free glycerol | about 0 | at most 0.02 wt% |

Only the properties the model can predict are checked.

## Process

1. **Methoxide preparation:** methanol is mixed with 20 wt% NaOH solution and joined with recycled methanol.
2. **Oil conditioning:** fresh and recycled oil are pumped to 4 bar and heated to 60 °C.
3. **Transesterification:** stirred reactor at 60 °C and 4 bar.
4. **Methanol recovery:** vacuum column at 0.2 bar returns 98 wt% methanol to the reactor.
5. **Water washing:** counter-current wash removes glycerol, catalyst and methanol from the ester phase.
6. **FAME purification:** vacuum column at 0.1 bar draws off the product; unconverted glycerides are recycled.
7. **Neutralisation and glycerol recovery:** H3PO4 neutralises the NaOH, the Na3PO4 is filtered out and a column recovers glycerol.

## Files

| File | Contents |
|---|---|
| `Biodiesel Production.apw` / `.bkp` | Aspen Plus model and backup |
| `Biodiesel Simulation Report.pdf` | Full report: equipment, stream table, mass and energy balances |
| `BioDiesel.pdf` | Process flow diagram |

Open the `.apw` or `.bkp` file in Aspen Plus V15 or later and run the simulation.

## Possible improvements

- Use the hot recycled oil to preheat the fresh feed, saving about 9.8 kW.
- Reduce the methanol and glycerol lost to the water stream.
- Review the reactor inlet pressure and the high bottom temperature (339 °C) of the FAME column.

## Limitations

- Reactor kinetics, volume and residence time are not part of the model data, so the conversion is not validated against experiment.
- Glycerides are represented as lumped pseudo-components.
- Cetane number, oxidation stability and cold-flow properties are outside the scope of the simulation.
