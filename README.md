# Remote Work Intelligence, Employee Productivity and Workplace Experience Analysis (2020–2021)

## Project Overview
This project analyzes remote-work survey responses from `2020` (`2020_rws.csv`, `1,507` rows, `73` columns) and `2021` (`2021_rws.csv`, `1,512` rows, `109` columns) to explore employee preferences for remote work, perceived hourly productivity, management perspectives, and organizational encouragement. The goal is to highlight how remote-work attitudes and support evolved between `2020` and `2021`, compare key respondent groups, and share practical takeaways for workplace planning.

## Key Findings
- **Full-Time Remote Preference Growth:** Preference for working remotely `100%` of the time increased from `10.42%` in `2020` to `25.73%` in `2021`, while moderate remote-work preferences (`10%` to `40%`) declined. Chi-square and Cramer's V tests confirm a statistically significant shift across survey waves.
- **Perceived Productivity & Management:** In `2021`, respondents report a median remote productivity score of `+20.0%` relative to working at the employer's workplace. Both managers (`Mean = +19.73%`, `Median = +20.0%`) and non-managers (`Mean = +15.35%`, `Median = +20.0%`) report positive gains, with Mann-Whitney U testing differences between groups.
- **Organizational Encouragement:** Agreement that organizations encouraged remote work rose from `48.61%` in `2020` to `62.76%` in `2021` (combined `Somewhat agree` and `Strongly agree`), led by an increase in `Strongly agree` from `19.49%` to `31.61%`.

## Visual Highlights
![Preferred Remote-Working Time Distribution (2020 vs. 2021)](figures/fig1_preference_2020_2021.png)
*Comparison of preferred remote-work time buckets across the 2020 and 2021 survey waves, highlighting the rise in full-time remote preference.*

![Perceived Remote Productivity Score Distribution (2021)](figures/fig2_productivity_2021.png)
*Distribution of self-reported remote productivity scores in 2021 relative to workplace performance, with the median marked at +20%.*

![Perceived Productivity by Management Responsibility (2021)](figures/fig3_productivity_managers.png)
*Comparison of perceived remote productivity distributions between respondents with management responsibilities and those without.*

![Top 8 Respondent Industries in 2021 Survey](figures/fig4_top_industries.png)
*Leading industries represented in the 2021 survey cohort.*

![Organizational Encouragement of Remote Work (2020 vs. 2021)](figures/fig5_encouragement_2020_2021.png)
*Shift in respondent agreement regarding employer encouragement of remote work between 2020 and 2021.*

## Libraries & Tools
- **Python 3.10+** & **Jupyter Notebook**
- **pandas & numpy** (data cleaning, category standardization, descriptive statistics)
- **scipy** (chi-square contingency tests, Cramer's V, Mann-Whitney U tests)
- **matplotlib & seaborn** (statistical charts and comparative visualizations)

## Installation Requirements
1. Clone this repository and navigate to the project folder:
   ```bash
   git clone <your-repository-url>
   cd <your-repository-folder>
