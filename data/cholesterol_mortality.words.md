# Words for cholesterol_mortality.csv

US adults in NHANES 1999-2018 with a blood test, linked to death records through 2019 (TidyTuesday, 17 Nov 2026).
One row is one person.

## Rows

- people, persons, participants, adults, respondents, patients, person

## Columns

- cycle: cycle, cycles, survey cycle, survey, wave, years, year | unit: | label: survey cycle
- age: age, ages, how old, older, old | unit: yrs | label: age
- sex: sex, gender, men and women | unit: | label: sex
- race: race, ethnicity, race and ethnicity, ethnic group | unit: | label: race and ethnicity
- total_chol: total cholesterol, cholesterol, chol, total chol | unit: mg/dL | label: total cholesterol
- hdl: hdl, good cholesterol, hdl cholesterol | unit: mg/dL | label: HDL
- ldl: ldl, bad cholesterol, ldl cholesterol | unit: mg/dL | label: LDL
- triglycerides: triglycerides, triglyceride, trigs, tg | unit: mg/dL | label: triglycerides
- non_hdl: non hdl, non-hdl, non hdl cholesterol | unit: mg/dL | label: non-HDL cholesterol
- tc_hdl_ratio: total to hdl ratio, cholesterol ratio, tc hdl ratio, ratio | unit: | label: total-to-HDL ratio
- ldl_hdl_ratio: ldl to hdl ratio, ldl hdl ratio | unit: | label: LDL-to-HDL ratio
- died: died, death, deaths, dying, die, mortality, death rate, dead, survival, survive | unit: % | label: died (by Dec 2019)
- followup_months: follow up, followup, follow-up, months of follow up | unit: months | label: follow-up
- cause_of_death: cause of death, causes of death, what they died of, died of, death causes | unit: | label: cause of death

## Values

- sex: Male = male, males, men, man | Female = female, females, women, woman
- race: Non-Hispanic White = white, non hispanic white | Non-Hispanic Black = black, non hispanic black | Mexican American = mexican american, mexican | Other Hispanic = other hispanic, hispanic | Other/Multi = other, multiracial, multi
- cause_of_death: Heart disease = heart disease, heart | Cancer = cancer | Cerebrovascular (stroke) = stroke | Chronic respiratory disease = respiratory, lung disease | Alzheimer's disease = alzheimer, alzheimers, dementia | Diabetes = diabetes | Accidents = accidents, accident | Kidney disease = kidney | Influenza and pneumonia = flu, pneumonia, influenza

## Time

- cycle

## Order

- cycle: 1999-2000, 2001-2002, 2003-2004, 2005-2006, 2007-2008, 2009-2010, 2011-2012, 2013-2014, 2015-2016, 2017-2018

## Bins

- age: 30, 40, 50, 60, 70, 80
- total_chol: 160, 200, 240, 280
- hdl: 30, 40, 50, 60, 70, 80
- ldl: 70, 100, 130, 160, 190
- triglycerides: 100, 150, 200, 500
- non_hdl: 100, 130, 160, 190, 220
- tc_hdl_ratio: 3, 4, 5, 6

## Outcomes

- died, followup_months, cause_of_death

## Ignore

- seqn, survey_weight, psu, strata

## Caution

- Unweighted: these numbers describe the people sampled, not the US population (that needs survey_weight, psu and strata).
- Older people have both more deaths and different cholesterol; compare like with like before reading a link as risk.
- Follow-up runs from 0 to 20 years, so earlier cycles had more time to see deaths.

## Try

- death rate by hdl
- death rate by total cholesterol
- now only for women
- death rate by age
- average hdl by sex and race
- how has average total cholesterol changed over the cycles
- most common causes of death
- what predicts death
- does high cholesterol cause death
- average cholesterol for mexican american women in their 50s
