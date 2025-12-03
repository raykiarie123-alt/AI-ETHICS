# WEEK7 Overview

This folder contains deliverables for the Week 7 AI ethics and fairness assignment. Each part is stored in its own subfolder, plus an optional bonus task.

## Structure
- `Part 1/answers.txt`: Short theoretical answers covering algorithmic bias, transparency vs. explainability, GDPR impacts, and an ethical principles matching exercise.
- `Part 2/answers.txt`: Case study responses on Amazon’s biased hiring tool and facial recognition in policing, including bias sources, mitigations, and policy recommendations.
- `Part 3/bias_audit.py`: Python workflow (requires AIF360, pandas, numpy, matplotlib, scikit-learn) that audits the COMPAS dataset for racial disparities, outputs fairness metrics (`fairness_metrics.json`), and saves an `fpr_disparity.png` visualization.
- `Part 3/report.txt`: ~300-word narrative summarizing the COMPAS audit findings and remediation steps.
- `Part 4/answers.txt`: Ethical reflection on building a mental-health chatbot aligned with responsible AI principles.
- `Bonus task/guideline.txt`: One-page policy guideline for ethical AI use in healthcare, covering patient consent, bias mitigation, and transparency.

## Running the COMPAS Audit (Part 3)
1. Install dependencies:  
   `pip install -r requirements.txt` *(if provided)* or `pip install aif360 pandas numpy matplotlib scikit-learn`.
2. From `Part 3`, run:  
   `python bias_audit.py`
3. Review the printed metrics, `fpr_disparity.png`, and `fairness_metrics.json`, then read `report.txt` for interpretation.

## Additional Notes
- All answers follow the requested formats within their respective folders.
- The COMPAS dataset files (`compas-analysis-master/…`) are included locally for reproducibility.
- Update the deliverables or rerun analyses by editing the corresponding files in each part.

