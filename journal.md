# Journal

Keeping another one like hour-detective — this time I'm only writing when the model is training and it will be shorter and more structured, mostly just notes.

| # | Change | CV F1 | Keep? |
|---|---|---|---|
| 1 | First LightGBM, 8 features + context | 0.6002 | yes |
| 2 | Wider settings search | 0.6010 | yes (tiny gain) |
| 3 | Still-stretch length | 0.6060 | yes |
| 4 | Whole-video averages and length | 0.6173 | yes |
| 5 | Short window minus whole-video average | 0.6202 | yes (small gain) |
| 6 | CLIP embeddings, tested on 1,500 videos | 0.7230 vs 0.7114 | no (within noise) |
| 7 | 1D CNN, alone and averaged with LightGBM | 0.5318 alone, 0.6124 averaged | no |
| 8 | 4x4 screen grid, tested on 1,500 videos | 0.7172 vs 0.7115 | no (within noise) |
| 9 | CLIP on 6,059 videos | 0.6279 vs 0.6202, range -0.005 to +0.026 | no (range includes zero) |

## Notes
- Fold scores after #5: 0.732, 0.727, 0.462, 0.578, 0.547
- Labels are inconsistent: some long pauses count as focused
- Some videos are camera footage, not screens

## Dec 13, Noisy Data vs. Me (Round 1)

Ok so CLIP. I was SO sure about this one. I used it like two years ago on a Focused Driving vs. Drowsy or Distracted Driving model and it worked great, so I figured it walks in, sees VS Code vs Fortnite and we're done. easy.

Nah. 0.7114 without it, 0.7230 with it, on the same 1,500 videos. Thats basically noise lol. Tried a 1D CNN too, 0.53 on its own. Mixed it with LightGBM and it still dragged it down, so LightGBM keeps the crown for now at 0.6202.

So I went digging thru the worst videos to see whos lying, the model or the labels. Turns out, its not always the model.

- One guy writing in a Google Doc the whole time: labelled 100% slacking. ok??
- A schematic just sitting there for over an HOUR (you can watch the clock in the corner go 17:40 -> 18:46): labelled no slacking at all. Sure buddy.
- 3D printer cam: the printer is working hard, the human apparently isnt. My model sees movement and goes "yep, busy".
- One video is just someones face on a webcam, completly missed it.

Fold 2 is the worst at 0.46 and theres no single villan, its a bit of everything spread across 85 people.

So yeah the data is noisy, way noisier than I thought. Honestly? Thats the fun part. Anyone can get a good score on clean data, I love a challenge.