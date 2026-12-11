# JobPulse — Egypt Digital Job-Market Intelligence

**DEPI Track:** AI & Data Science

JobPulse is a data science project that analyzes digital-economy job advertisements in Egypt and turns job-market data into practical career insights. It helps users explore demanded skills, discover suitable job roles, identify skill gaps, and find related learning opportunities.

> **Data note:** JobPulse is an analytical project based on historical and snapshot datasets. It is **not** a live feed of current vacancies and should not be used as a source of current job availability or salary guarantees.

## What JobPulse includes

- **Overview:** Key project indicators and high-level market findings.
- **Market Explorer:** Explore job advertisements by category, city, and career level, including skills, tools, experience, and salary information where available.
- **Skill Trends:** Compare historical skill rankings and the later employer-tag snapshot, while accounting for differences in collection methods.
- **Career Intelligence:** Match a user's skills to job and role profiles, highlight skill gaps, and surface related jobs and courses using the project datasets.
- **AI Career Tutor:** A separate educational skill-learning experience. It explains skills and learning concepts independently of the job-market dataset.
- **Methodology & Limits:** Review the analytical approach, model evaluation, and known data limitations.

## Data sources

| Source | Dataset details | Project use |
|---|---|---|
| Wuzzuf historical job-post sample (Kaggle) | About 21,850 ads from January 2014 to May 2016; 11,302 are in the digital-economy scope | Main historical job sample and skill extraction |
| Wuzzuf recent-jobs snapshot (Kaggle) | 2,533 ads; 1,390 are in scope; no dates are available | Employer-tag snapshot and job recommendations |
| O*NET 31.0 Technology Skills | About 8,800 technologies | Technology and skill vocabulary |
| Coursera courses and skills (Kaggle) | 3,404 rows and 2,792 unique courses | Course matching and learning paths |
| O*NET Essential Skills | 910 occupations × 10 general skills | Cleaned as a supporting dataset; not used in current recommendations |

The repository includes the processed CSV files required by the dashboard under data/processed/. The original source datasets are not redistributed in full; refer to their source pages and licenses for access and usage terms.

## Universal CV Analyzer

The **CV Analyzer** is designed as a broader, cross-industry CV skills reader—not only a search box for skills already present in the JobPulse job-ad dataset.

It currently:

- Accepts selectable-text **PDF** and **DOCX** resumes and extracts their text locally in the Streamlit session.
- Detects skills using both the project's skill aliases and an additional curated cross-industry baseline vocabulary spanning technology, business, finance, marketing, HR, engineering, healthcare, education, legal, operations, and transferable skills.
- Shows detected skills even when they do not appear in the JobPulse job-ad vocabulary.
- Keeps dataset-based recommendations separate: role-profile comparisons, skill-gap priorities, and matching vacancies use only skills that map to the project's processed reference data.
- Provides practical learning actions for identified skill gaps and labels profile coverage as a comparison indicator—not a hiring probability or model-accuracy score.

**Important scope distinction:** the wider vocabulary improves CV skill recognition, but it does not create external vacancies, validate every profession, or make JobPulse a live job-search service. If a detected skill has no match in the project dataset, it can still appear in the CV skill profile, while dataset-based job and role recommendations may be unavailable. The current cross-industry vocabulary is a curated baseline, not a complete occupational taxonomy or a validated import of ESCO/O*NET.

**File and privacy notes:** scanned/image-only PDFs are not OCR-processed and may not yield text. The analyzer reads the uploaded document for the current analysis; avoid uploading sensitive information you do not want processed in the app environment.

## Data and modeling workflow

The analysis notebooks are intended to be followed in this order:

1. **01_data_cleaning.ipynb** — clean the source datasets, standardize city names, remove HTML and duplicates, and define the digital-economy scope.
2. **02_eda.ipynb** — explore job-ad patterns across time, categories, cities, experience, and salary.
3. **03_skills_extraction.ipynb** — build a shared skill vocabulary and extract skills from job-ad text.
4. **04_market_analysis.ipynb** — analyze skills by category and city, tool combinations, salary by skill, and skill trends.
5. **05_modeling.ipynb** — build and evaluate job-category classification, role profiles, job recommendations, skill-gap analysis, and learning-path matching.
6. **app.py** — run the Streamlit dashboard.

## Model evaluation

| Component | Reported result |
|---|---|
| 7-class job-category classifier | 71.8% accuracy versus a 46.4% baseline; macro F1 = 0.58 |
| Time-based classifier test | 72.0% accuracy when trained on 2014–2015 and tested on 2016 |
| Job recommender | The same role appears in the top 10 in 42% of simulated tests, versus 5% for random picks |
| Role recommender | Correct role appears in the top 3 in 64% of tests, versus a 10% baseline; top-1 result is 38% |

These are project evaluation results on simulated test cases, not guarantees of real-world recommendation performance.

## Key findings in the historical skill comparison

Skills whose rankings rose in the 2014–2016 historical sample include AngularJS, Bootstrap, Git, API, SEO, and JavaScript. Skills whose rankings fell include CRM, Flash, SharePoint, AJAX, and Java.

## Repository structure

```text
.
├── app.py
├── requirements.txt
├── SETUP.md
├── README.md
├── 01_data_cleaning.ipynb
├── 02_eda.ipynb
├── 03_skills_extraction.ipynb
├── 04_market_analysis.ipynb
├── 05_modeling.ipynb
└── data/
    └── processed/
        ├── coursera_clean.csv
        ├── dashboard_jobs.csv
        ├── essential_skills_clean.csv
        ├── job_pool.csv
        ├── job_skills.csv
        ├── role_profiles.csv
        ├── skill_idf.csv
        ├── skill_stats.csv
        ├── skill_vocabulary.csv
        └── tech_dictionary.csv
```

## Setup and local run

For complete installation instructions, environment setup, troubleshooting, and run commands, see **[SETUP.md](SETUP.md)**.

Quick start:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens locally at http://localhost:8501.

## Limitations and responsible interpretation

- The main job-ad sample covers 2014–2016; the later Wuzzuf snapshot has no dates. The project does not represent today's live job market.
- The source ads come from one platform and overrepresent Cairo and Giza.
- Salary ranges belong to the 2014–2016 period and are advertised ranges, not verified actual pay.
- Historical skills were extracted from ad text, while the later snapshot uses employer-provided tags. Their percentages are not directly comparable; the project compares rankings instead.
- About a quarter of skills in role profiles do not have a matching Coursera course.
- Model tests use simulated users built from job ads, not real job seekers.

## Credits and licenses

- This project uses the **O*NET 31.0 Database**, provided by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA), under the **CC BY 4.0** license. O*NET is a trademark of USDOL/ETA. The information was modified for this project; USDOL/ETA has not approved, endorsed, or tested these modifications.
- Job-ad and course data are sourced from public Kaggle datasets. Refer to each dataset's own license and terms.
- This project is intended for educational and research purposes.
