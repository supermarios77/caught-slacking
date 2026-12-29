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
| 10 | Second-stage LightGBM on out-of-fold probabilities | 0.6211 | no |
| 11 | Shift segments by ±3 s | best shift is 0 | no |
| 12 | Probability calibration | 0.6024 | no |
| 13 | Soft boundary labels | 0.6162 | no |
| 14 | Drop or down-weight the worst videos | 0.6186 / 0.6104 / 0.6199 | no |
| 15 | Soft negatives (0.6 × out-of-fold probability) | 0.6243, range 0.000 to +0.009 | parked |
| 16 | LightGBM rounds 100–700, 3-seed bagging | 0.6201 at 100–200; 0.6156 at 500; 0.6130 at 700; 0.6183 bagged | no, 300 stays |
| 17 | CLIP similarity features (typical screen, return to earlier, opening screen) | 0.6182 | no |
| 18 | Zero-shot CLIP text-prompt scores | 0.6235, range -0.007 to +0.015 | no |
| 19 | Moving-screen model with CLIP PCA32 + text scores | 0.6260, range -0.0009 to +0.013 | yes, shipped |
| 20 | Separate thresholds for frozen vs moving rows | best setting is the current one | no |
| 21 | Hysteresis decoding | best setting reduces to the current rule | no |
| 22 | Longer windows (±60 and ±120 s) | 0.6247 vs 0.6260, range -0.007 to +0.004 | no |
| 23 | Trained on box-style 1 fps frames | 0.6212 vs 0.6206 on the same frames | yes, matches what gets scored |
| 24 | 25% blend with an embedding-change model | 0.6240 vs 0.6212, range -0.002 to +0.008 | yes (small, not proven) |

## Notes
- Fold scores after #19: 0.7405, 0.7274, 0.4580, 0.5935, 0.5587
- Labels are inconsistent: some long pauses count as focused
- Some videos are camera footage, not screens
- 48% of unfocsed seconds are in segments over 30 s, so long segments dominate
- Only 29% unfocused seconds are on mobing rows, but 63% of the ones i miss are
- An oracle that knew which videos contain any slack scores only 0.6748. I read that as the ceiling, but it shows nthing about timing, so it isn't one
- Picking settings on the other folds gives 0.6245 vs 0.6260, so tuning barely inflates my score
- Watched the 10 worst videos: several false alarms are quiet real work (tiny typing looks frozen), and most big misses need to know what's on screen

## Ships & Live Scores
- Dec 19, ship #1: live 0.6769, CV 0.6202
- Dec 22, ship #2: live 0.6735, CV 0.6260
- Dec 23, ship #3: live 0.6827, CV 0.6212
- Dec 24, ship #4: live 0.6798, CV 0.6240
- Dec 29, ship #7: live 0.7186, CV 0.633 (best before it: 0.7154)
- The live board is 36 people and the paired-gain spread there is about 0.0135 give or take, so the drop is noise.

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

## Dec 22, Noisy Data vs. Me (Round 2)

CLIP again (because i can't let it go). Turns out it DOES work, you just have to keep it away from the frozen screens and make it answer questions in english instead of looking at pixels. "Is this a screenshot of a code editor" "is this youtube". 26 of those. Zero shot. The most embarassing way to gain 0.006 but here we are.

0.6202 to 0.6260. The range is -0.0009 to +0.013 so it could still be nothing, but the median is +0.006 and Im choosing to belive in it. Shipped.

Live score: 0.6735. Down from 0.6769.

Down. After the improvment. Cool.

So I simulated 36 random people (about the size of the live board) and the gap swings +-0.0135 just from who gets picked. A drop that size happens about 1 in 8 times even when the model is better. The leaderboard isnt telling me anything its just a mood lol.

What didnt work (all scratch, code not kept, numbers are all I have):

- second stage model on the first ones predictions, 0.6211
- shifting segments by a few seconds, best shift is 0. the model was already lined up, rude
- calibrating probabilities, 0.6024. worse. ok
- soft boundary labels, 0.6162
- throwing out the worst videos, 0.6186 and 0.6104
- more rounds, 500 gives 0.6156 and 700 gives 0.6130. 300 was fine the whole time
- averaging 3 seeds, 0.6183. averaging made it WORSE. I dont even know how
- CLIP "does this look like the usual screen" features, 0.6182
- seperate thresholds for frozen vs moving, best answer was the one I already had
- fancy hysteresis decoding, best answer was the rule I already had

Notice the theme. Everything clever I add lands right back on the number I started with. I think the model is fine and the labels are the ceiling.

Correction: the labels are noisy, but i havrn't shown they're the ceiling. My model was trained on different frames from the ones the box gives it, and I never measured that.

Stuff I learnt:

- 48% of slacking seconds are inside segments longer than 30s. long boring pauses are basically the whole game
- only 29% of slacking seconds are on moving screens but 63% of the ones I miss are. so the hard part is exactly where I cant see. great
- soft negatives got 0.6243 with a range of 0.000 to +0.009. parked, it leaks a little

My computer hasn't been thrown across the floor. Yet.

## Dec 26–29, Starting Over (`new-model` branch)

Threw everything out and rebuilt from an empty folder. The point was to write code straight into VS Code instead of my usual Colab workflow so my hours actually count, so a lower score than my live ship is fine.

| # | Change | CV F1 | Keep? |
|---|---|---|---|
| 1 | Freeze rule: under 0.3% of pixels change for 8+ s | 0.609 | yes, as the baseline |
| 2 | 32 movement features + CLIP squeezed to 80 numbers, one BiGRU | 0.622 | yes |
| 3 | Average of two BiGRUs | 0.625 | yes, this is the new model |
| 4 | Half #3, half my old model (0.630 on its own) | 0.633 | yes, shipped |

Fold scores for #3: 0.576, 0.801, 0.467, 0.594, 0.596

Side tests. These used a different split of people, where the two-BiGRU model gets 0.632 (0.631 with an earlier feature set), so don't compare them with the table above:

| Idea | Result | Keep? |
|---|---|---|
| Average with my old model | 0.635 vs 0.631 | yes, became #4 |
| Add a LightGBM to the average (idea from the public competenter repo) | 0.633 vs 0.632, range -0.003 to +0.008 | no |
| Noise-tolerant training | 0.630 vs 0.631 | no |
| Learn from unlabelled videos | 0.630 vs 0.631 | no |
| Stretched training data | 0.629 vs 0.631 | no |
| CLIP as one single score | 0.623 vs 0.631 | no |
| No CLIP at all | 0.616 vs 0.631 | no, CLIP stays |
| Mirage instead of CLIP, on 900 moving frames | AUC 0.716 vs 0.803 | no |

Bugs that got me:

- `start - end` instead of `end - start`
- `Path("/data")` instead of `Path("data")`. It found no files and scored a perfect 0.000
- `asetype`, `long1p` and `isinfinite`, none of which exist
- `0.003` instead of `0.03` in the same-screen feature. The worst one, because nothing crashes, the feature is just wrong

Stuff I learnt:

- A one-line freeze rule gets 0.609 and the whole neural network gets 0.625. Freezes are still most of the game
- Same model, different split of people: 0.632 or 0.625. Folds go from 0.47 to 0.80, so who's in the test matters more than any tweak I tried
- Split by person, not by video, or the model gets marked on people it already knows

### The mix

The old model comes back. Each second's score is half new model, half old, with a cutoff of 0.30.

- Beats the new model in all 5 folds, range +0.004 to +0.014
- Against the old model the range is -0.006 to +0.013, so that gain isn't proven
- Leak check: the old trees get 0.619 on people they never saw and 0.804 on people they trained on. That's why every score here only uses models that never saw the person
- The old timeline network was trained on everyone, so it had to be retrained fold by fold to get a fair score

Live score: 0.7186, up from 0.7154. 1st on the public board on Dec 29. The lead is 0.0017 and the board is only 30% of the videos, so it could still flip.
