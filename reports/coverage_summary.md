# AirPulseIndia — PM2.5 station coverage audit

Period: 2022-01-01 to 2025-09-30  
Network: CPCB CAAQM  
Stations with PM2.5 observations: 555  
States: 32  
Cities: 291

## Quality bands

{
  "weak": 257,
  "strong": 176,
  "usable": 122
}

## State summary

      state_name  stations_with_pm25  strong  usable  weak  stations_with_3plus_strong_years  mean_audit_window_coverage_pct
   Uttar Pradesh                  55      41      12     2                                42                       87.981455
           Delhi                  39      37       0     2                                37                       92.400000
     West Bengal                  22      14       0     8                                14                       72.113182
           Bihar                  35      13      17     5                                13                       79.833714
       Karnataka                  40      13       8    19                                15                       70.317250
  Madhya Pradesh                  29      10       8    11                                14                       69.360345
       Rajasthan                  46       8       2    36                                18                       69.270652
          Punjab                   8       8       0     0                                 8                       94.282500
     Maharashtra                  95       7      18    70                                10                       59.744421
       Telangana                  14       4       8     2                                 4                       79.047857
         Gujarat                  17       4       6     7                                 7                       75.587059
      Tamil Nadu                  36       4       5    27                                 4                       48.351111
         Haryana                  31       3      21     7                                16                       70.322903
  Andhra Pradesh                  12       3       1     8                                 4                       66.735833
      Chandigarh                   3       3       0     0                                 3                       93.756667
           Assam                   9       1       3     5                                 3                       70.294444
    Chhattisgarh                  14       1       0    13                                 3                       64.490714
Himachal Pradesh                   1       1       0     0                                 1                       89.210000
      Puducherry                   1       1       0     0                                 1                       92.140000
          Kerala                   9       0       6     3                                 0                       65.137778

## City summary

    city_name  stations_with_pm25  strong  usable  weak  stations_with_3plus_strong_years  mean_audit_window_coverage_pct
        Delhi                  39      37       0     2                                37                       92.400000
      Kolkata                   7       7       0     0                                 7                       94.757143
      Lucknow                   6       6       0     0                                 6                       95.146667
         Agra                   6       5       1     0                                 5                       90.738333
        Patna                   6       5       1     0                                 6                       93.405000
    Hyderabad                  14       4       8     2                                 4                       79.047857
      Chennai                   9       4       3     2                                 4                       77.373333
    Moradabad                   7       4       2     1                                 4                       74.978571
    Ghaziabad                   4       4       0     0                                 3                       94.870000
        Noida                   4       4       0     0                                 4                       93.925000
       Mumbai                  29       3      13    13                                 6                       69.073448
    Bengaluru                  12       3       4     5                                 4                       72.492500
     Varanasi                   4       3       1     0                                 4                       91.077500
       Howrah                   5       3       0     2                                 3                       68.014000
       Kanpur                   4       3       0     1                                 3                       78.070000
   Chandigarh                   3       3       0     0                                 3                       93.756667
         Gaya                   3       3       0     0                                 2                       91.496667
    Prayagraj                   3       3       0     0                                 3                       93.576667
     Gurugram                   4       2       2     0                                 2                       76.217500
       Jaipur                   6       2       1     3                                 3                       77.583333
       Meerut                   3       2       1     0                                 2                       91.323333
  Muzaffarpur                   3       2       1     0                                 2                       90.590000
    Bhagalpur                   2       2       0     0                                 2                       87.650000
Greater Noida                   2       2       0     0                                 2                       95.730000
    Ahmedabad                   9       1       4     4                                 3                       74.988889

## Screening thresholds

- Strong: audit-window hourly coverage >=80% and at least 38/45 included months with >=80% coverage.
- Usable: audit-window hourly coverage >=65% and at least 34/45 included months with >=60% coverage.
- Weak: below the usable threshold.

Year-by-year coverage is reported separately; `minimum_annual_coverage_pct` is the lowest annual coverage across the included years.

These are screening rules only. Before modelling, inspect timestamp duplicates, long gaps, outliers,
sensor changes and station-specific reporting patterns.

Source: XKDR Forum, India Air Quality Database; underlying CPCB CAAQM network.
