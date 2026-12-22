"""Run one workbench job in a process separate from the Streamlit server."""

import sys

from kernalagent.benchmarking.experiment import save_result
from kernalagent.agent.model_api import model_settings
from kernalagent.benchmarking.pair import execution_lock
from kernalagent.runtime.inputs import InvalidInput
from kernalagent.evidence.archive import redact
from kernalagent.workbench.service import Workbench, preview_plan


def run(root, run_id, attempt, *, archive=False):
    workbench = Workbench(root)
    folder = workbench.job_dir(run_id)
    with execution_lock(folder / "worker.lock"):
        job = workbench.read_job(run_id)
        if job["attempt"] != attempt or (job["worker"] == "finished" and job.get("kind") != "source"):
            return

        finished = job["worker"] in ("finished", "invalid_evidence")
        job["worker"] = "active"
        save_result(folder / "job.json", job)
        try:
            if job.get("kind") == "source":
                from kernalagent.agent.runner import run_source

                directory = workbench.run_dir(run_id)
                packed = (directory / "evidence.zip").is_file()
                if not packed and not (directory / "summary.json").is_file():
                    if finished:
                        raise ValueError("missing completed evidence")
                    run_source(directory, job, folder / "source.py", folder / "inputs.json")
                if archive or packed:
                    from kernalagent.evidence.artifacts import compact

                    with execution_lock(directory / "optimization.lock"):
                        compact(directory, apply=True)
            else:
                from kernalagent.agent.task import TaskRunner

                runner = TaskRunner(workbench.root)
                if job["action"] == "resume":
                    runner.resume(run_id)
                else:
                    preview = preview_plan(job["plan_key"], job["budget"])
                    if preview["digest"] != job["plan_digest"]:
                        raise ValueError("提交后实验计划发生变化，请重新提交。")
                    runner.start(preview["plan_path"], job["goal"], job["budget"], run_id=run_id,
                                 settings=model_settings(job["mode"], timeout=75))
            job["worker"] = "finished"
        except InvalidInput as error:
            job.update(worker="invalid_input", error=redact(str(error)) + " 请检查源码或输入约束，使用新的 run_id 重新提交。")
        except (ValueError, TypeError, KeyError, IndexError, AssertionError) as error:
            if job.get("kind") == "source":
                job.update(worker="invalid_evidence", error=f"{type(error).__name__}: {redact(str(error))} 请检查源码、分析记录或检查点，修复后新建任务。")
            else:
                job.update(worker="failed", error=redact(str(error)))
        except Exception as error:
            job.update(worker="failed", error=redact(str(error)))
        save_result(folder / "job.json", job)


if __name__ == "__main__":
    run(*sys.argv[1:], archive=True)
