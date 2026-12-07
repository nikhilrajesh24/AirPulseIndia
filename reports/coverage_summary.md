# AirPulseIndia — PM2.5 station coverage audit

Period: 2024-01-01 to 2024-12-31  
Network: CPCB CAAQM  
Stations with PM2.5 observations: 536  
States: 31  
Cities: 281

## Quality bands

{
  "strong": 356,
  "usable": 98,
  "weak": 82
}

## State summary

    state_name  stations_with_pm25  strong  usable  weak  stations_with_3plus_strong_years  mean_annual_coverage_pct
   Maharashtra                  91      65      11    15                                 0                 84.143516
 Uttar Pradesh                  53      49       4     0                                 0                 93.254906
     Rajasthan                  46      41       5     0                                 0                 94.097826
         Delhi                  39      33       4     2                                 0                 92.716923
     Karnataka                  39      22      12     5                                 0                 83.630513
       Haryana                  30      21       7     2                                 0                 85.853000
Madhya Pradesh                  29      21       3     5                                 0                 83.407241
        Odisha                  19      16       3     0                                 0                 91.825789
   West Bengal                  22      15       0     7                                 0                 79.857727
         Bihar                  32      14      14     4                                 0                 82.696250
       Gujarat                  17      10       4     3                                 0                 80.791765
    Tamil Nadu                  34       8       5    21                                 0                 54.792647
        Punjab                   8       8       0     0                                 0                 95.131250
  Chhattisgarh                  14       7       5     2                                 0                 83.862857
         Assam                   9       6       3     0                                 0                 86.966667
     Telangana                  14       5       6     3                                 0                 80.159286
Andhra Pradesh                  11       5       5     1                                 0                 84.911818
    Chandigarh                   3       3       0     0                                 0                 96.706667
   Uttarakhand                   3       3       0     0                                 0                 94.340000
        Kerala                   7       1       4     2                                 0                 70.358571

## City summary

       city_name  stations_with_pm25  strong  usable  weak  stations_with_3plus_strong_years  mean_annual_coverage_pct
           Delhi                  39      33       4     2                                 0                 92.716923
          Mumbai                  28      20       2     6                                 0                 84.587500
       Bengaluru                  11       7       4     0                                 0                 89.424545
         Chennai                   9       7       0     2                                 0                 77.132222
         Kolkata                   7       7       0     0                                 0                 96.968571
       Ahmedabad                   9       6       2     1                                 0                 85.060000
          Jaipur                   6       6       0     0                                 0                 95.630000
         Lucknow                   6       6       0     0                                 0                 95.868333
       Moradabad                   6       6       0     0                                 0                 93.226667
           Patna                   6       6       0     0                                 0                 93.846667
       Hyderabad                  14       5       6     3                                 0                 80.159286
     Navi Mumbai                   7       5       1     1                                 0                 83.691429
            Agra                   6       5       1     0                                 0                 90.491667
         Jodhpur                   5       5       0     0                                 0                 96.380000
            Pune                   7       4       1     2                                 0                 72.012857
       Ghaziabad                   4       4       0     0                                 0                 96.442500
          Nashik                   4       4       0     0                                 0                 94.585000
           Noida                   4       4       0     0                                 0                 95.522500
Pimpri-Chinchwad                   8       3       1     4                                 0                 70.197500
        Jabalpur                   4       3       1     0                                 0                 90.425000
          Nagpur                   4       3       1     0                                 0                 92.507500
        Varanasi                   4       3       1     0                                 0                 90.985000
          Howrah                   5       3       0     2                                 0                 70.782000
        Gurugram                   4       3       0     1                                 0                 77.925000
         Gwalior                   4       3       0     1                                 0                 83.705000

## Screening thresholds

- Strong: annual hourly coverage >=80% and >=10 months with >=80% coverage.
- Usable: annual hourly coverage >=65% and >=9 months with >=60% coverage.
- Weak: below the usable threshold.

These are screening rules only. Before modelling, inspect timestamp duplicates, long gaps, outliers,
sensor changes and station-specific reporting patterns.

Source: XKDR Forum, India Air Quality Database; underlying CPCB CAAQM network.
