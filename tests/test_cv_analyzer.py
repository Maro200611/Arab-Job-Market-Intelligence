"""Focused unit tests for the JobPulse CV Analyzer."""
import unittest

import pandas as pd

from cv_analyzer import extract_skills, recommend_roles, recommend_jobs


class CVAnalyzerTests(unittest.TestCase):
    def test_aliases_map_to_canonical_skill_and_ignore_ambiguous_short_tokens(self):
        vocabulary = {
            "powerbi": "Power BI",
            "power bi": "Power BI",
            "excel": "Excel",
            "r": "R",
            "c": "C",
        }
        found = extract_skills(
            "Experienced with PowerBI, Excel reporting, and strong communication.",
            vocabulary,
        )
        self.assertEqual(found, ["Excel", "Power BI"])

    def test_role_coverage_uses_canonical_skill_names(self):
        profiles = pd.DataFrame([
            {"role": "Data Analyst", "skill": "SQL", "share_%": 60},
            {"role": "Data Analyst", "skill": "Power BI", "share_%": 40},
            {"role": "Designer", "skill": "Figma", "share_%": 100},
        ])
        result = recommend_roles({"SQL"}, profiles, top_n=2)
        self.assertEqual(result.iloc[0]["Role"], "Data Analyst")
        self.assertEqual(result.iloc[0]["Profile coverage"], 60.0)

    def test_job_match_returns_matching_job(self):
        jobs = pd.DataFrame([
            {"job_title": "BI Analyst", "company": "Example", "city": "Cairo",
             "work_mode": "Hybrid", "skills": "SQL|Power BI", "exp_min": 1},
            {"job_title": "Designer", "company": "Studio", "city": "Giza",
             "work_mode": "On-site", "skills": "Figma|Illustrator", "exp_min": 2},
        ])
        result = recommend_jobs({"SQL"}, jobs, {"SQL": 2.0, "Power BI": 1.5}, top_n=5)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["Job title"], "BI Analyst")
        self.assertIn("Power BI", result.iloc[0]["Skills to develop"])


if __name__ == "__main__":
    unittest.main()
