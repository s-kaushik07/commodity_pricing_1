# Data QA Report (TN monthly aggregate)

Expected monthly grid: 2011-01-01 to 2024-12-31
Month-over-month flag threshold: |change| >= 40.0%

## Per crop summary

     crop  rows  expected_months  missing_months  duplicate_dates  outlier_mom_moves      start        end    mean_price     std_price
0    Rice   154              168              14                0                  0 2011-01-01 2024-12-01   2967.818182    566.077147
1   Wheat   154              168              14                0                  0 2011-01-01 2024-12-01   2896.142857    693.497977
2   Maize   154              168              14                0                  1 2011-01-01 2024-12-01   1967.409091    600.812844
3  Cotton   124              168              44                0                  2 2011-01-01 2024-12-01  34321.344086  10522.171918
4    Gram   152              168              16                0                  1 2011-01-01 2024-12-01   7481.480263   2419.800553

## Issue counts

issue   large_mom_change  missing_month
crop                                   
Cotton                 2             44
Gram                   1             16
Maize                  1             14
Rice                   0             14
Wheat                  0             14

Total flagged issues: 106