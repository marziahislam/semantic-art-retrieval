# Qualitative test examples

Frozen CLIP vs. each split's validation-selected model, on the test sets.
Examples are the median case in each category, not hand-picked.

## Visual vs. contextual comments

Comments are scored by a rough word list (visible things like colors, figures, objects vs.
history like commissions, dates, patrons). Recall in percent.

| Split | Comments | Model | n | R@1 | R@10 | MRR |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| artist_disjoint | most visual 25% | frozen | 523 | 14.53 | 42.83 | 0.2415 |
| artist_disjoint | most visual 25% | both_2blocks | 523 | 18.36 | 53.15 | 0.2979 |
| artist_disjoint | most contextual 25% | frozen | 525 | 8.00 | 28.38 | 0.1434 |
| artist_disjoint | most contextual 25% | both_2blocks | 525 | 10.10 | 36.38 | 0.1889 |
| artist_disjoint | all | frozen | 2089 | 9.67 | 34.47 | 0.1811 |
| artist_disjoint | all | both_2blocks | 2089 | 12.35 | 42.80 | 0.2239 |
| official | most visual 25% | frozen | 268 | 23.88 | 59.70 | 0.3531 |
| official | most visual 25% | both_4blocks | 268 | 33.58 | 69.78 | 0.4532 |
| official | most contextual 25% | frozen | 268 | 11.94 | 39.55 | 0.2127 |
| official | most contextual 25% | both_4blocks | 268 | 20.52 | 53.73 | 0.3159 |
| official | all | frozen | 1069 | 18.05 | 50.23 | 0.2832 |
| official | all | both_4blocks | 1069 | 26.94 | 64.73 | 0.3909 |

## Selected examples

### artist_disjoint: improved

![improved](figures/artist_disjoint_improved.png)

Query `18789-guard412.jpg`: frozen rank 5, both_2blocks rank 1. Names its artist: yes. Picked from 127 queries in this category.

> The painting shows a view of the entrance to the Grand Canal with the church of Santa Maria della Salute and the Punta della Dogana. This composition was repeated by Guardi several times with differences in the boats …

### artist_disjoint: worsened

![worsened](figures/artist_disjoint_worsened.png)

Query `31465-odysseus.jpg`: frozen rank 7, both_2blocks rank 18. Names its artist: no. Picked from 652 queries in this category.

> The painting represents a scene from the Odysseia in an early Renaissance setting. It is severely damaged.

### artist_disjoint: visual failure

![visual_failure](figures/artist_disjoint_visual_failure.png)

Query `39777-03parma.jpg`: frozen rank 83, both_2blocks rank 51. Names its artist: no. Picked from 212 queries in this category.

> This portrait is an early work by Titian. The sitter is Gian Giacomo Bartolotti (1465/70-1530), the scion of a well-known family of physicians active in various towns - Bologna, Cremona and Venice - in northern Italy. …

### artist_disjoint: contextual failure

![contextual_failure](figures/artist_disjoint_contextual_failure.png)

Query `33947-herculet.jpg`: frozen rank 89, both_2blocks rank 66. Names its artist: yes. Picked from 311 queries in this category.

> Ferdinando Gonzaga (1587-1626), after becoming the sixth duke of Mantua, commissioned new pictorial decoration for the ducal apartments. To decorate the galleries halls of his palace of delights, the duke commissioned …

### official: improved

![improved](figures/official_improved.png)

Query `18638-3view3lr.jpg`: frozen rank 5, both_4blocks rank 1. Names its artist: no. Picked from 149 queries in this category.

> The picture shows the left and right wings of the third view of the Isenheim Altarpiece

### official: worsened

![worsened](figures/official_worsened.png)

Query `35815-summerfl.jpg`: frozen rank 5, both_4blocks rank 12. Names its artist: yes. Picked from 266 queries in this category.

> Ruysch's works at the end of the seventeenth century are characterised by their soft light, harmonious colours and gentle, elegant composition. This painting is signed lower right: Rachel Ruysch

### official: visual failure

![visual_failure](figures/official_visual_failure.png)

Query `16534-s_jerome.jpg`: frozen rank 177, both_4blocks rank 49. Names its artist: no. Picked from 64 queries in this category.

> This panel is from the upper register of a reconstructed polyptych. The companion panels in the upper register show Sts Sebastian and Peter, the Crucifixion and St Lawrence. The main panels with which the upper …

### official: contextual failure

![contextual_failure](figures/official_contextual_failure.png)

Query `19863-2guildf3.jpg`: frozen rank 40, both_4blocks rank 59. Names its artist: no. Picked from 108 queries in this category.

> This painting is a copy of the portrait of Lady Mary Guildford (Art Museum, Saint Louis) executed in the mid-sixteenth century by an anonymous English artist

