# Base-Pair Prediction in RNA Using an Attention U-Net

Henry Cussatt

December 2026

## Overview

Through the use of an attention U-Net carrying no built-in knowledge of base complementarity, a model can be trained to recognize paired regions of a nucleic acid sequence. With the addition of a bilinear pair head and a two-dimensional refinement stage, it can also predict a complete base-pair table.

On a synthetic task requiring a 15-base motif to be matched against its reverse complement elsewhere in the read, the model reached an accuracy of 0.995 and a Dice score of 0.947 while carrying no pairing rule of any kind. Applied to RNA structures determined largely by comparative sequence analysis, with whole families held out of training, the same architecture reached a base-pair F1 of 0.449 against RNAfold’s 0.580 on identical windows, 27 times faster.

The synthetic result demonstrates that the architecture learns pairing rather than memorizing sequence; the real-structure result demonstrates that the quantity of available structural data, and not the architecture, sets the ceiling on further progress.

A learned model attempting this folding task begins with very little, as it sees one sequence and no thermodynamic parameters. Any pairing rule it applies has to be recovered from the training data, so this project seeks to answer whether a model of modest size can recover such a rule at all, and whether having recovered it the model can compete with alternative classical models.

## Model

The model is an attention U-Net operating on a 200-base window. A sequence is one-hot encoded into a 4 by 200 matrix, and a convolutional encoder reduces it to 100 tokens of two bases each, which an attention layer then compares against one another before a decoder restores the original resolution (Figure 1):

- Convolution 9 wide with GELU activation, giving 16 by 200, followed by a convolution 3 wide, giving 16 by 200
- Neighboring positions merged to 16 by 100, followed by two convolutions 3 wide, giving 24 by 100
- A bridge convolution 3 wide with no activation, giving 128 by 100, plus a learned position embedding, producing 100 tokens
- One attention layer of 2 heads at 64 dimensions each, followed by a feed-forward network of 128 to 256 to 128
- A decoder restoring 200 positions, taking encoder features at each level through skip connections, down to 16 channels

To this encoder is added a layer referred to here as the raw view: a single linear convolution reading the 16 bases surrounding each position in steps of two bases, added to the bridge output. The convolution has no activation and performs no mixing across tokens, so its effect is to hand the attention layer an unaltered copy of the local sequence alongside the encoder’s processed features. Without it, attention can only compare features that the encoder has already blended across neighboring positions, obfuscating the model’s ability to locate these pairs when the given motif is random.

![Model architecture with the raw view](images/figure-01.png)

Figure 1: The encoder, attention layer and decoder, with the raw view that is added to the bridge. Dashed green arrows are the aligned skip connections; the dashed purple path is the raw view.

Two output heads sit on the decoder. For the motif task, a class head takes the maximum of each decoder channel across the 200 positions and reduces it through one linear layer to a single score for whether the read contains a motif with a partner, while a mask head marks which positions belong to that motif.

For base-pair prediction the mask head is replaced by a bilinear pair head. Two separate convolutions project the decoder features into vectors a and b at each position c, and the score for a pair between positions i and j is their inner product, offset by a learned bias indexed by a bucketed separation between the two positions:

```latex
S_{ij} = \sum_{c} a_c(i)\, b_c(j) + \beta_{d(i,j)}, \qquad P = \tfrac{1}{2}\left(S + S^{\mathsf{T}}\right)
```

The matrix is symmetrized because pairing is mutual. The separation bias encodes geometry rather than chemistry: loop closure imposes a minimum distance between paired positions, and the energetic cost of a loop grows with its length. Nothing in the bias indicates which bases pair with which, so complementarity remains something the model must learn.

A pair head of this form scores each cell from two per-base vectors, which means that no candidate pair is visible to any other during scoring. A refinement stage follows for that reason: dilated two-dimensional convolutions applied over the pair matrix as a residual correction, with the output layer initialized to zero so that the stage begins as an exact identity.

```latex
P' = P + g(P), \qquad g(\cdot)\big|_{\text{init}} = 0
```

Each cell of the matrix thereby gains a view along the diagonal, which carries the stacking of adjacent pairs, and across its own row and column, which carry the competing partners for the same base. The matrix is pooled to 100 by 100 before refinement and the correction upsampled back, matching the resolution at which the trunk operates.

## Setup

The project ran in two main experiments. The first explores whether the architecture can learn complementarity at all, using synthetic reads in which the answer is known exactly.

The second asks whether the same architecture, extended to predict a full pair table, can compete with RNAfold on real molecules.

### Synthetic motif reads

Each read is 200 bases. A positive read carries a 15-base motif at a random position and its reverse complement elsewhere, so that the strand could fold back on itself into a hairpin (Figure 2). The motif differs in every read, which rules out memorization of any one sequence.

![Anatomy of a positive read](images/figure-02.png)

Figure 2: A positive read, with the motif, its partner and two chance lookalikes marked. Below, the two arms set against one another base by base. In the version used for most of the project, every motif base was forced to differ from the template base above it.

Two kinds of negative were used. The first carries neither a motif nor a reverse complement. The second, referred to here as a reverse-complement-only negative, carries a sequence and its reverse complement that do not form the intended pair, so that a model cannot pass by accepting any partner-shaped window it finds. Reads were drawn at 50% positive, 25% neither, and 25% reverse-complement-only, and fresh reads were generated at every pass rather than cycling a fixed corpus.

Reads of every kind contain windows that resemble a motif without being one, and the difference between kinds is slight. A background read contains 2.46 motif-shaped windows on average, a reverse-complement-only negative 2.75, and a positive read 3.68.

Counting such windows therefore carries a model only so far: a counting strategy reaches an accuracy of 0.646 against a chance level of 0.500, while an oracle given the exact pairs reaches 0.999 (Figure 3). The counting baseline of 0.646 is accordingly the figure that any version solving the intended task has to clear.

![Baselines and acceptance of an unseen motif](images/figure-03.png)

Figure 3: Left, the accuracy available to chance, to counting and to an oracle given the exact pairs. Right, the share of reads accepted when a perfect pair is built from 15-mers the model has never seen.

Motif generation was changed once during the project, and the change is reported with the results below. In the first version each base of the motif was forced to differ from the template CTGGACGTACATGCA; in the final version the motif is drawn freely at random with no template involved.

### Attention supervision

To make the pairing relation learnable, an extra loss term was added that rewards attention head 1 for sending attention from a motif’s tokens to its partner’s, and in the reverse direction. This term was applied at full strength for the first 15 passes, decayed across passes 16 to 25, and removed entirely from pass 26 onward, leaving 40 passes with no supervision of attention at all. A fine-tuning phase of 150 further passes then decayed the learning rate from 0.001 to 0.0001.

### Synthetic base-pair corpus

For base-pair prediction, a corpus of random RNA sequences was generated and folded with RNAfold, and the resulting minimum free energy pair table recorded as the training label. The same generator can store the partition function’s pairing probabilities in place of the single best structure, giving soft targets rather than hard ones.

### Real structures and the family-held-out split

Real structures were taken from ArchiveII, a collection whose structures were determined largely by comparative sequence analysis rather than by folding. Molecules longer than one window were cut into 200-base windows, with the window position chosen to retain the greatest number of complete pairs, and pairs crossing a window edge discarded since the model cannot see the partner.

Molecules shorter than one window are padded. Padding with invented flanking sequence would create pairing opportunities absent from the real molecule, so the padding uses a code that is not a base at all, mapped to an all-zero one-hot vector, with the loss, the decoder and the metrics all masked to the real positions. Nothing can pair into the padding because no cell there is ever scored. Molecules shorter than 50 bases were discarded.

The members of a family in ArchiveII are homologous, with closely related sequences and closely related structures. A split made at the level of windows would therefore place near-copies of the same molecule in both training and test, and any score reported from it would measure memorization of a few folds. Families were instead kept whole and assigned to exactly one split each, and the training notebook refuses to proceed if any family appears in more than one.

### Training stages

Training runs in two stages. Stage 1 pretrains on the synthetic corpus, where data is effectively unlimited. Stage 2 fine-tunes on the real structures, beginning with a short phase in which the trunk is frozen and only the output heads are trained, and stopping early on validation F1.

### Decoding and metrics

The pair head produces a matrix of probabilities rather than a structure, so pairs were accepted greedily in order of confidence subject to two constraints: a pair that crosses an already accepted pair is rejected, and any resulting helix shorter than 3 base pairs is discarded, following the exclusion of isolated pairs in thermodynamic folding.

All structural results are reported as base-pair precision, recall and F1 against the reference pair table. Timing was measured with device synchronization forced, since GPU work is queued asynchronously and an unsynchronized timer measures the time taken to queue a computation rather than to perform it.

## Results

After the motif leak in Lab 4 was closed by randomizing the motif in every read and adding reverse-complement-only negatives, that original architecture reached an accuracy of 0.582, below the counting baseline of 0.646, and drew masks on 91.6% of negative reads. At that stage it was marking every window that could plausibly have been a motif.

Attention supervision changed this, as after the hint was applied and slowly withdrawn (as described under Attention supervision), accuracy rose above 0.9 (Figure 4). The subsequent fine-tuning phase reduced false alarms from 2.2% to 0.8%. A further adjustment was made to the relationship between the two outputs: the model had been capable of returning a negative call alongside a faintly marked motif, and the call was made to dominate, deleting any mask beneath a negative result. Measured across four seeds, that version gave the results in Table 1, and only the supervised runs cleared the counting baseline at all (Figure 5).

![Attention to the partner and outputs across training](images/figure-04.png)

Figure 4: Above, the share of a motif’s attention landing on its partner, for the taught head and the untaught one, against the supervision schedule. Below, accuracy, localization, the partner effect and the false-mask rate across the same passes. Head 1 holds near 0.40 long after the hint is withdrawn at pass 26.

| Metric | Value |
| --- | --- |
| Accuracy | 0.9937 ± 0.0014 |
| Missed pairs | 0.38 ± 0.13% |
| False alarms | 0.89 ± 0.18% |
| Dice | 0.925 ± 0.009 |
| False masks | 0.89 ± 0.18% |

Table 1: Motif detection across four seeds, with motifs generated from the template.

![Four supervised seeds against the original notebook](images/figure-05.png)

Figure 5: Left, validation accuracy across passes for four seeds. Right, final test accuracy per seed against the original notebook, with the counting baseline and the oracle marked.

### Attention head roles and attribution

The two attention heads divided the task between them. Head 1 performs the pairing and the masking, with 0.4 of its attention landing on the motif’s actual partner, while head 2 carries the class call. The model’s reliance on the partner is direct rather than inferred: replacing a read’s partner arm with an unrelated sequence flips 98% of its calls, a swing of 97 percentage points (Figure 6). Ablation confirms the division of labour, as removing head 2 dropped accuracy to 0.51, which is chance, while removing head 1 left accuracy at chance and localization below it (Figure 7).

![Calls by read kind, partner swap, and attention maps](images/figure-06.png)

Figure 6: Above left, calls by read kind. Above right, each read’s score with its true partner against its score once the partner is swapped. Below, the attention maps of the two heads on one read, with the motif and partner positions marked.

![Head ablation](images/figure-07.png)

Figure 7: Accuracy and localization with each head replaced by its average. The dashed line is chance for the class call.

Attention indicates where the model looked, which is not the same as what moved its output, so DeepLIFT attributions were computed to address this. Gradient times input and a direct in-silico mutagenesis scan of every possible single-base edit were computed alongside them, as a check on the DeepLIFT results (Figure 8).

Each of these methods assigns every base in the read a share of the credit for one of the model’s outputs. Whether that credit crosses between the two arms is what shows that the partner is being used, so the measurement asks that when given the mask output at a certain position inside one arm, how much of the credit for it falls on the other arm?

A single arm covers 15 of a read’s 200 positions, so credit spread evenly across the read would leave 7.5% of it on the other arm, and a figure near 7.5% means the partner is contributing nothing.

![In-silico mutagenesis, gradient times input, and DeepLIFT over one read](images/figure-08.png)

Figure 8: Three attribution methods over the same read. Solid boxes mark the motif and its partner, dotted boxes mark chance lookalikes. All three concentrate on the two arms and ignore the lookalikes.

| Model | Accuracy | Attribution mass on the partner arm |
| --- | --- | --- |
| Five variants trained without attention supervision | 0.58 – 0.64 | 0.004 – 0.069 |
| Supervised, pass 15 | 0.637 | 0.287 |
| Supervised, pass 25 | 0.869 | 0.358 |
| Supervised, pass 35 | 0.930 | 0.366 |

Table 2: Share of absolute DeepLIFT attribution falling on the partner arm taking the mask output at a position inside the opposite arm. Chance is 7.5%.

![Attribution on the partner arm against accuracy](images/figure-09.png)

Figure 9: Left, the share of attribution falling on the partner arm, which separates the supervised models from the rest. Right, the share falling anywhere inside the two arms, which separates nothing.

Models trained without attention supervision sit at or below chance, indicating that the partner arm contributed nothing to their output whatever else they were doing (Figure 9). The supervised models run at four to five times chance, and the figure rises with accuracy, which is the clearest available evidence that supervision altered what the model computes rather than only what it scores.

A direct probe of the decision rule agreed with the attribution, but exposed a severe problem with what the model actually learned. While this model was given training data that is generated from randomly shuffling a given template motif, a truly random 15-mer presented with its own exact reverse complement was accepted only 14% of the time (Figure 10).

![Probe specificity across training](images/figure-10.png)

Figure 10: Share of constructed reads called positive, for ten kinds of probe, at four points in training. Bars are the final pass; the open markers are earlier passes.

### The template artifact and the raw view

Stress testing of the model in Table 1 showed that it was solving a different problem than intended. Since each motif had been generated by forcing every base to differ from the template, a motif was only allowed to share no bases with the template whatsoever. Permitting a motif to match the template in even one position dropped accuracy to approximately 13%. Sweeping the resemblance directly (Figure 11), the share of perfect pairs called positive falls to 18% as soon as one motif base matches the template, bottoms near 10%, and climbs back only as the motif approaches the template itself. The model had learned to locate a 15-mer conspicuously unlike the template and then find that sequence’s reverse complement, which succeeds on the generated data without constituting a general pairing rule.

With the generator changed to draw a freely random motif on every pass, the same architecture held at the same performance as random chance. The raw view described above was added for this reason, and with it in place the model reached the results in Table 3 on freely random motifs.

![Dependence on template resemblance](images/figure-11.png)

Figure 11: Every test read holds a perfect pair; only the motif’s resemblance to the template varies. The model trained on template-avoiding motifs collapses as soon as one base matches, while the model trained on freely random arms is unaffected.

| Metric | Value |
| --- | --- |
| Accuracy | 0.995 |
| Dice | 0.947 |
| False masks | 1.4% |

Table 3: Motif detection with freely random motifs and the raw view.

### Stem definitions applied to real hairpins

Extending the task toward real structure requires allowing imperfect stems, since real helices carry bulges, mismatches, internal loops and wobble pairs.

The model trained on perfect 15-base stems shows exactly that limitation when probed (Figure 12). It generalizes readily in some directions, accepting any perfect stem of about 14 base pairs or more, and tolerating loops from zero to 160 bases despite being trained only on loops of five or more. It does not generalize in the direction that matters, as a single mismatch inside a 15-base stem drops acceptance to 35%, and a single G–U pair, unseen in training, drops it to 29%.

![Generalisation in stem length, loop length, mismatches and G-U pairs](images/figure-12.png)

Figure 12: The model trained on freely random arms, probed outside its training distribution. It accepts longer and shorter perfect stems and loops of any length, and rejects stems carrying a mismatch or a G–U pair.

Once a stem is permitted to be imperfect, a threshold must be set for how imperfect, and candidate definitions were tested against real pri-miRNA hairpins and against random 200-base RNA reads.

| Stem definition | Real hairpins identified | Random reads accepted |
| --- | --- | --- |
| Strict, no breaks permitted | 0 of 9 | 0.0% |
| Loose enough to identify most | 6 of 9 | 46.7% |
| Most permissive variant tested | 6 of 9 | 15% |

Table 4: Stem definitions tested against real pri-miRNA hairpins and random RNA.

No definition separated real hairpins from random sequence. Random RNA of this length folds into substantial imperfect duplexes of its own, so most windows contain something that a permissive definition will accept as a stem. A binary question of the form used up to this point therefore has no stable answer on a real sequence, and the task was changed to predict the pair table directly.

### Base-pair prediction on synthetic structures

Measured on one fixed checkpoint, the decoding constraints described above raise F1 substantially over unconstrained greedy matching.

| Decoding | F1 |
| --- | --- |
| Greedy, unconstrained | 0.333 |
| With the nesting constraint | 0.390 |
| With a 3 base pair helix floor | 0.425 |

Table 5: Effect of decoding constraints on one fixed checkpoint.

The refinement stage was the largest single contribution of the project. Adding it raised synthetic test F1 from 0.431 to 0.559 for a 1.5% increase in parameter count. The share of predicted pairs crossing another predicted pair fell from 99.0% to 84.6%, and mean predicted helix length rose from 2.65 to 3.08 base pairs against 4.48 in the reference structures. Both remain short of the reference structures, so the stage is a partial rather than a complete correction.

The model carried into the real-structure experiments has 624,014 parameters and reaches a synthetic test F1 of 0.547, with precision 0.651 and recall 0.472. On the same synthetic windows truncated at points no pair spans and padded as described above, F1 is 0.574, with precision 0.690 and recall 0.491. Padding therefore costs nothing: a padded window offers fewer candidate pairs and fewer opportunities for an incorrect long-range call, which makes it the easier case.

### Real structures compared with RNAfold

On families withheld from training, the model and RNAfold were scored on identical windows (Table 6, Figure 13).

|  | Precision | Recall | F1 | ms per window |
| --- | --- | --- | --- | --- |
| RNAfold | 0.547 | 0.616 | 0.580 | 11.0 |
| This model | 0.542 | 0.383 | 0.449 | 0.41 |

Table 6: Base-pair accuracy on 1,011 windows from held-out families, with RNAfold scored on the same windows.

![Base-pair accuracy and speed against RNAfold](images/figure-13.png)

Figure 13: Left, precision, recall and F1 on the held-out families. Right, milliseconds per window, measured with device synchronization forced.

The model reaches 77% of RNAfold’s F1 at 27 times its speed, and does not exceed it. The composition of the gap is more informative than its size: precision is effectively equal at 0.542 against 0.547, while recall differs by a wide margin, 0.383 against 0.616. A pair the model marks is about as likely to be correct as a pair RNAfold marks, but a great many real pairs go unmarked.

| Family | Windows | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| tRNA | 557 | 0.578 | 0.416 | 0.484 |
| RNase P | 454 | 0.525 | 0.368 | 0.432 |

Table 7: The two held-out families scored separately. Every tRNA window is a padded short molecule.

Fine-tuning on real structures contributed very little (Figure 14). Validation F1 peaked at pass 1 at 0.366, against 0.359 recorded after the frozen-trunk phase that precedes any training of the trunk itself, placing the entire contribution of fine-tuning at approximately 0.007. Across the following ten passes, training F1 rose from 0.478 to 0.572 while validation F1 declined and the gap between them nearly doubled, from 0.120 to 0.232.

![Stage 2 training and validation F1 across passes](images/figure-14.png)

Figure 14: Training and validation base-pair F1 across the fine-tuning passes, with the gap between them shaded. Pass 0 trains the output heads only.

## Conclusions

Across both experiments, the architecture learned base pairing readily from synthetic data and was limited on real data by the quantity of structural examples rather than by its capacity.

With a freely random motif, no template, and no pairing rule anywhere in the model, the final version of the first design reached an accuracy of 0.995 and a Dice score of 0.947.

The binary form of the question does not survive contact with real sequence, however. No stem definition tested separated real pri-miRNA hairpins from random RNA of the same length, because random RNA folds into substantial imperfect duplexes of its own, and the project was redirected to predicting the pair table for that reason.

The next two-dimensional refinement stage raised synthetic F1 from 0.431 to 0.559 for 1.5% more parameters, reducing crossing predictions from 99.0% to 84.6% and raising mean helix length from 2.65 to 3.08 base pairs. Nothing attempted afterward moved the result by more than run-to-run variation.

Against RNAfold on identical windows from held-out families, the model reached an F1 of 0.449 against 0.580, at 27 times the speed, but still did not exceed it. Precision was effectively equal, at 0.542 against 0.547, while recall fell well short, at 0.383 against 0.616. The remaining limit is the real-structure stage: fine-tuning contributed approximately 0.007, peaking at pass 1 and overfitting from pass 2 onward.

RNAfold is the natural comparison for this model, but the two-stage design places a bound on what that comparison can show. Stage 1 trains against RNAfold’s own output, so unlimited synthetic data purchases a progressively better imitation of RNAfold and nothing beyond it. Every point above RNAfold’s score must come from the real-structure stage, and the comparison above shows that stage contributing almost nothing before it begins to memorize.
