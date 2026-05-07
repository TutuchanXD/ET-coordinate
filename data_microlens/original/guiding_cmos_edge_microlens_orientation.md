# Microlens guider orientation check

Boresight center: RA=269.15833333 deg, Dec=-29.37722222 deg
Roll used in projection: 10.40000000 deg
Focal length: 5160.000 mm

## Detector center sky positions

| detector | focal_x_mm | focal_y_mm | ra_deg | dec_deg |
| --- | ---: | ---: | ---: | ---: |
| guide_top | -31.750000 | 110.590000 | 269.01656438 | -28.10591742 |
| guide_left | -110.590000 | -31.750000 | 267.69779134 | -29.49432539 |
| guide_bottom | 31.750000 | -110.590000 | 269.30368911 | -30.64837328 |
| guide_right | 110.590000 | 31.750000 | 270.61529136 | -29.24424234 |

## Consistency summary

- guide_top declination > guide_bottom declination: yes
- guide_right right ascension > guide_left right ascension: yes
- ETguider-compatible point loop order is bottom -> right -> top -> left.
- Compatible file places corner-like transitions near point indices 0, 100, 200, 300 for each cmos_id.

## Interpretation

- The detector naming is consistent with the projected sky locations under the chosen boresight and roll angle if both checks above are 'yes'.
- If the physical roll convention changes, regenerate the CSV with a different --roll-from-north-deg value and re-check this report.
