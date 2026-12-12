# Journal

Keeping another one like hour-detective — this time I'm only writing when the model is training and it will be shorter and more structured, mostly just notes.

| # | Change | CV F1 | Keep? |
|---|---|---|---|
| 1 | First LightGBM, 8 features + context | 0.6002 | yes |
| 2 | Wider settings search | 0.6010 | yes (tiny gain) |
| 3 | Still-stretch length | 0.6060 | yes |
| 4 | Whole-video averages and length | 0.6173 | yes |
| 5 | Short window minus whole-video average | 0.6202 | yes (small gain) |

## Notes
- Fold scores after #5: 0.732, 0.727, 0.462, 0.578, 0.547
- Labels are inconsistent: some long pauses count as focused
- Some videos are camera footage, not screens