# Journal

Keeping another one like hour-detective — this time I'm only writing when the model is training and it will be shorter and more structured, mostly just notes.

| # | Change | CV F1 | Keep? |
|---|---|---|---|
| 1 | First LightGBM, 8 features + context | 0.6002 | yes |
| 2 | Wider settings search | 0.6010 | yes (tiny gain) |
| 3 | Still-stretch length | 0.6060 | yes |
| 4 | Whole-video averages and length | 0.6173 | yes |

## Notes
- Fold scores after #3: 0.732, 0.716, 0.441, 0.575, 0.523
- Labels are inconsistent: some long pauses count as focused
- Some videos are camera footage, not screens