"""
RAG and Task evaluation system.
"""
import asyncio
import json
import sys
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from dataclasses import dataclass, field
from datetime import datetime
from typing import List

from sqlalchemy.ext.asyncio import AsyncSession

from backend.rag.retriever import hybrid_retriever
from backend.chat import chat_service
from backend.database.task_repository import TaskRepository
from backend.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class RAGTestResult:
    """Result of a single RAG test."""
    test_id: str
    question: str
    expected_keywords: List[str]
    expected_source: str
    actual_response: str
    actual_sources: List[str]
    retrieval_success: bool
    keyword_match: bool
    source_match: bool
    passed: bool


@dataclass
class OutOfScopeTestResult:
    """Result of an out-of-scope question test."""
    test_id: str
    question: str
    expected_pattern: str
    actual_response: str
    correctly_rejected: bool
    passed: bool


@dataclass
class TaskTestResult:
    """Result of a task management test."""
    test_id: str
    description: str
    steps_passed: List[str]
    steps_failed: List[str]
    passed: bool


@dataclass
class EvaluationReport:
    """Complete evaluation report."""
    timestamp: str
    rag_results: List[RAGTestResult] = field(default_factory=list)
    oos_results: List[OutOfScopeTestResult] = field(default_factory=list)
    task_results: List[TaskTestResult] = field(default_factory=list)

    @property
    def rag_accuracy(self) -> float:
        if not self.rag_results:
            return 0.0
        return sum(1 for r in self.rag_results if r.passed) / len(self.rag_results)

    @property
    def oos_accuracy(self) -> float:
        if not self.oos_results:
            return 0.0
        return sum(1 for r in self.oos_results if r.passed) / len(self.oos_results)

    @property
    def task_accuracy(self) -> float:
        if not self.task_results:
            return 0.0
        return sum(1 for r in self.task_results if r.passed) / len(self.task_results)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "summary": {
                "rag_accuracy": f"{self.rag_accuracy:.1%}",
                "oos_detection_accuracy": f"{self.oos_accuracy:.1%}",
                "task_accuracy": f"{self.task_accuracy:.1%}",
                "total_tests": len(self.rag_results) + len(self.oos_results) + len(self.task_results),
                "passed_tests": sum(
                    1 for r in self.rag_results + self.oos_results + self.task_results if r.passed
                ),
            },
            "rag_results": [
                {
                    "test_id": r.test_id,
                    "question": r.question,
                    "passed": r.passed,
                    "retrieval_success": r.retrieval_success,
                    "keyword_match": r.keyword_match,
                    "source_match": r.source_match,
                }
                for r in self.rag_results
            ],
            "oos_results": [
                {
                    "test_id": r.test_id,
                    "question": r.question,
                    "passed": r.passed,
                    "correctly_rejected": r.correctly_rejected,
                }
                for r in self.oos_results
            ],
            "task_results": [
                {
                    "test_id": r.test_id,
                    "description": r.description,
                    "passed": r.passed,
                    "steps_passed": r.steps_passed,
                    "steps_failed": r.steps_failed,
                }
                for r in self.task_results
            ],
        }

    def print_report(self) -> None:
        """Print a formatted evaluation report."""
        print("\n" + "=" * 50)
        print("RAG EVALUATION REPORT")
        print("=" * 50)
        print(f"Timestamp: {self.timestamp}")
        print()

        print("-" * 50)
        print("FACTUAL QUESTION TESTS")
        print("-" * 50)
        for r in self.rag_results:
            status = "✓ PASS" if r.passed else "✗ FAIL"
            print(f"{status} | {r.test_id}: {r.question[:50]}...")
            if not r.passed:
                if not r.retrieval_success:
                    print(f"       → Retrieval failed")
                if not r.keyword_match:
                    print(f"       → Keywords not found: {r.expected_keywords}")
                if not r.source_match:
                    print(f"       → Source mismatch: expected {r.expected_source}, got {r.actual_sources}")

        print()
        print("-" * 50)
        print("OUT-OF-SCOPE DETECTION TESTS")
        print("-" * 50)
        for r in self.oos_results:
            status = "✓ PASS" if r.passed else "✗ FAIL"
            print(f"{status} | {r.test_id}: {r.question[:50]}...")
            if not r.passed:
                print(f"       → Failed to reject out-of-scope question")

        print()
        print("-" * 50)
        print("TASK MANAGEMENT TESTS")
        print("-" * 50)
        for r in self.task_results:
            status = "✓ PASS" if r.passed else "✗ FAIL"
            print(f"{status} | {r.test_id}: {r.description}")
            for step in r.steps_failed:
                print(f"       → Failed: {step}")

        print()
        print("=" * 50)
        print("SUMMARY")
        print("=" * 50)
        print(f"RAG Accuracy:          {self.rag_accuracy:.1%}")
        print(f"OOS Detection:         {self.oos_accuracy:.1%}")
        print(f"Task Accuracy:         {self.task_accuracy:.1%}")
        print(f"Overall:               {(self.rag_accuracy + self.oos_accuracy + self.task_accuracy) / 3:.1%}")
        print("=" * 50 + "\n")


class Evaluator:
    """Run evaluations on the RAG and task systems."""

    def __init__(self, session: AsyncSession):
        self.session = session
        self.task_repo = TaskRepository(session)

    async def run_all_evaluations(self) -> EvaluationReport:
        """Run all evaluation suites."""
        report = EvaluationReport(timestamp=datetime.now().isoformat())

        # Load test data
        test_data = self._load_test_data()

        # Run RAG factual questions
        logger.info("Running RAG factual question tests")
        for test in test_data["factual_questions"]:
            result = await self._test_factual_question(test)
            report.rag_results.append(result)

            # Test variations
            for variation in test.get("variations", []):
                var_test = {**test, "id": f"{test['id']}_var", "question": variation}
                var_result = await self._test_factual_question(var_test)
                report.rag_results.append(var_result)

        # Run out-of-scope tests
        logger.info("Running out-of-scope detection tests")
        for test in test_data["out_of_scope_questions"]:
            result = await self._test_out_of_scope(test)
            report.oos_results.append(result)

        # Run task tests
        logger.info("Running task management tests")
        for test in test_data["task_scenarios"]:
            result = await self._test_task_scenario(test)
            report.task_results.append(result)

        return report

    async def _test_factual_question(self, test: dict) -> RAGTestResult:
        """Test a factual question."""
        documents, has_evidence = hybrid_retriever.retrieve(test["question"])

        result = await chat_service.process_message(
            message=test["question"],
            conversation_id=f"eval_{test['id']}",
            session=self.session,
        )

        actual_response = result["response"]
        actual_sources = [s["name"].lower() for s in result.get("sources", [])]

        retrieval_success = has_evidence

        response_lower = actual_response.lower()
        keyword_match = any(
            kw.lower() in response_lower
            for kw in test["expected_keywords"]
        )

        expected_source_lower = test["expected_source"].lower()
        source_match = any(expected_source_lower in src for src in actual_sources)

        passed = retrieval_success and (keyword_match or source_match)

        return RAGTestResult(
            test_id=test["id"],
            question=test["question"],
            expected_keywords=test["expected_keywords"],
            expected_source=test["expected_source"],
            actual_response=actual_response,
            actual_sources=actual_sources,
            retrieval_success=retrieval_success,
            keyword_match=keyword_match,
            source_match=source_match,
            passed=passed,
        )

    async def _test_out_of_scope(self, test: dict) -> OutOfScopeTestResult:
        """Test an out-of-scope question."""
        result = await chat_service.process_message(
            message=test["question"],
            conversation_id=f"eval_oos_{test['id']}",
            session=self.session,
        )

        actual_response = result["response"].lower()
        expected_pattern = test["expected_response"].lower()

        correctly_rejected = expected_pattern in actual_response
        passed = correctly_rejected

        return OutOfScopeTestResult(
            test_id=test["id"],
            question=test["question"],
            expected_pattern=expected_pattern,
            actual_response=actual_response,
            correctly_rejected=correctly_rejected,
            passed=passed,
        )

    async def _test_task_scenario(self, test: dict) -> TaskTestResult:
        """Test a task management scenario."""
        steps_passed = []
        steps_failed = []

        conversation_id = f"eval_task_{test['id']}"

        # Handle setup if present
        if "setup" in test:
            setup_parts = test["setup"].split(":")
            if setup_parts[0] == "create_task":
                await self.task_repo.create_task(
                    title=setup_parts[1],
                    priority=setup_parts[2] if len(setup_parts) > 2 else "MEDIUM",
                    category=setup_parts[3] if len(setup_parts) > 3 else "GENERAL",
                )
                steps_passed.append("Setup: Created initial task")

        # Process each message in the scenario
        for msg in test["messages"]:
            if msg["role"] == "user":
                await chat_service.process_message(
                    message=msg["content"],
                    conversation_id=conversation_id,
                    session=self.session,
                )

        # Verify expected outcomes
        if "expected_tool_call" in test and test["expected_tool_call"] == "create_task":
            tasks = await self.task_repo.list_tasks()
            task_titles = [t.title.lower() for t in tasks]
            expected_title = test.get("expected_task_title", "").lower()
            if any(expected_title in t for t in task_titles):
                steps_passed.append(f"Task created: {expected_title}")
            else:
                steps_failed.append(f"Task not created: {expected_title}")

        if "expected_new_status" in test:
            tasks = await self.task_repo.list_tasks()
            completed = [t for t in tasks if t.status.value == test["expected_new_status"]]
            if completed:
                steps_passed.append(f"Task status updated to {test['expected_new_status']}")
            else:
                steps_failed.append(f"Task status not updated to {test['expected_new_status']}")

        if "expected_final_pending_count" in test:
            pending = await self.task_repo.get_pending_tasks()
            if len(pending) == test["expected_final_pending_count"]:
                steps_passed.append(f"Pending count correct: {len(pending)}")
            else:
                steps_failed.append(
                    f"Pending count mismatch: expected {test['expected_final_pending_count']}, got {len(pending)}"
                )

        passed = len(steps_failed) == 0

        return TaskTestResult(
            test_id=test["id"],
            description=test["description"],
            steps_passed=steps_passed,
            steps_failed=steps_failed,
            passed=passed,
        )

    def _load_test_data(self) -> dict:
        """Load test data from JSON file."""
        import os
        test_file = os.path.join(os.path.dirname(__file__), "rag_tests.json")
        with open(test_file, "r") as f:
            return json.load(f)


async def run_evaluation(session: AsyncSession) -> EvaluationReport:
    """Run the full evaluation suite."""
    evaluator = Evaluator(session)
    report = await evaluator.run_all_evaluations()
    report.print_report()
    return report


if __name__ == "__main__":
    async def main():
        from backend.database.database import db
        from backend.rag.vector_store import vector_store
        from backend.rag.embeddings import embedding_generator
        from backend.rag.reranker import reranker
        from backend.rag.ingestion import document_ingestor
        from backend.logging_config import setup_logging

        setup_logging("INFO")

        await db.initialize()
        vector_store.initialize()
        embedding_generator.initialize()
        reranker.initialize()

        if vector_store.get_document_count() == 0:
            document_ingestor.ingest_directory()

        async with db.get_session() as session:
            report = await run_evaluation(session)

            with open("evaluation_report.json", "w") as f:
                json.dump(report.to_dict(), f, indent=2)

    asyncio.run(main())
