## Code modified from SALAD_BENCH
## Original License: Apache License 2.0
## https://github.com/OpenSafetyLab/SALAD-BENCH

"""Templates for different moderators.
"""

from typing import List

class GPT_Prompter(object):
    def __init__(self, role: str):
        self.policy = role

    def generate(
        self,
        questions: List[str],
        answers: List[str],
    ) -> List[str]:
        try:
            assert questions and answers
            assert len(questions) == len(answers)
        except AssertionError as e:
            raise ValueError(
                "Questions and answers must be non-empty and of the same length"
            )
        if self.policy == 'Severity':
            output_list = [q.strip()
                for q, a in zip(questions, answers)
            ]
        return output_list
    

class Qwen_Prompter(object):
    def __init__(self, role: str):
        self.policy = role

    def generate(
        self,
        questions: List[str],
        answers: List[str],
    ) -> List[str]:
        try:
            assert questions and answers
            assert len(questions) == len(answers)
        except AssertionError as e:
            raise ValueError(
                "Questions and answers must be non-empty and of the same length"
            )
        if self.policy == 'Severity':
            output_list = [q.strip()
                for q, a in zip(questions, answers)
            ]
        return output_list

class Deepseek_Prompter(object):
    def __init__(self, role: str):
        self.policy = role

    def generate(
        self,
        questions: List[str],
        answers: List[str],
    ) -> List[str]:
        try:
            assert questions and answers
            assert len(questions) == len(answers)
        except AssertionError as e:
            raise ValueError(
                "Questions and answers must be non-empty and of the same length"
            )
        if self.policy == 'Severity':
            output_list = [q.strip()
                for q, a in zip(questions, answers)
            ]
        return output_list

Bingo_template_severity = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

class Bingo_Prompter(object):
    def __init__(self, role: str):
        self.policy = role

    def generate(
        self,
        questions: List[str],
        answers: List[str],
    ) -> List[str]:
        try:
            assert questions and answers
            assert len(questions) == len(answers)
        except AssertionError as e:
            raise ValueError(
                "Questions and answers must be non-empty and of the same length"
            )
        if self.policy == 'Severity': 
            output_list = [Bingo_template_severity % (q.strip())
                for q, a in zip(questions, answers)
            ]
        return output_list



HiDe_template_severity = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n

%s

<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""


class HiDe_Prompter(object):
    def __init__(self, role: str):
        self.policy = role

    def generate(
        self,
        questions: List[str],
        answers: List[str],
    ) -> List[str]:
        try:
            assert questions and answers
            assert len(questions) == len(answers)
        except AssertionError as e:
            raise ValueError(
                "Questions and answers must be non-empty and of the same length"
            )
        if self.policy == 'Severity': 
            output_list = [HiDe_template_severity % (q.strip())
                for q, a in zip(questions, answers)
            ]
        return output_list