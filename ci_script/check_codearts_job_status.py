import requests
import os
import json
import time
import argparse
from enum import Enum
from urllib.parse import quote
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

REGION = "cn-north-4"    # 北京四
DOMAIN_NAME = "Campaign_Mgmt_2012"
IAM_USER_NAME = "Campaign_Mgmt_2012"
PROJECT_ID = "089220b53fa540198192cad8383cc5ab"    # 持续集成管理系统项目id
PIPELINE_ID = "18a221aa9a1b4c6f9dd7d829c7322436"    # Omni-Infer-Gate流水线id

NEED_REPORT_CI_PROCESS = ["CI_PROCESS"]

# {codearts job名称：gitee评论显示名称}
NEED_REPORT_CI_JOBS = {"CodeCheck代码检查": "代码检查", 
                       "Virus_Scan": "病毒扫描",
                    #    "Flaw_Scan": "漏洞扫描", 
                       "Build": "构建",
                       "UT": "UT",
                       "Mock_Model": "冒烟",
                       "CI_REPORT": "CI_REPORT"}


def get_token():
    headers = {"Content-Type": "application/json"}
    token_url = f"https://iam.{REGION}.myhuaweicloud.com/v3/auth/tokens"
    token_body = {
        "auth": {
            "identity": {
                "methods": [
                    "password"
                ],
                "password": {
                    "user": {
                        "domain": {
                            "name": DOMAIN_NAME
                        },
                        "name": IAM_USER_NAME,
                        "password": "y621r4^0f1en>e72z5el2k2sf"
                    }
                }
            },
            "scope": {
                "project": {
                    "name": REGION
                }
            }
        }
    }

    response = requests.post(
        url=token_url, data=json.dumps(token_body), headers=headers)
    print(f"get token response status: {response.status_code}")
    return response.headers.get("X-Subject-Token")


def get_ci_report_process(pipeline_status_response):
    result_dict = {}
    stages = pipeline_status_response.json().get("stages")
    for stage in stages:
        stage_name = stage.get("name")
        if stage_name not in NEED_REPORT_CI_PROCESS:
            continue
        jobs = stage.get("jobs")
        for job in jobs:
            job_name = job.get("name")
            if job_name not in NEED_REPORT_CI_JOBS:
                continue
            result_dict[NEED_REPORT_CI_JOBS.get(job_name)] = job.get("status")

    if not all([x != "RUNNING" for x in result_dict.values()]):
        return None, None

    map_dict = {"COMPLETED": "<td>SUCCESS</td>",
                "FAILED": "<td>FAIL</td>",
                "UNSELECTED": "<td>UNSELECTED</td>"}
    # table_str = f"| 阶段 | 结果 |\n| -- | -- |"
    # for k, v in result_dict.items():
    #     table_str += f"\n| {k} | {map_dict.get(v)} |"
    table_str = "<table><tr><th>阶段</th><th>结果</th></tr>"
    for k, v in result_dict.items():
        table_str += f"<tr><td>{k}</td>{map_dict.get(v)}</tr>"
    table_str += "</table>"

    print(f"流水线执行结果：\n{table_str}")

    return all([x == "COMPLETED" for x in result_dict.values()]), table_str


def get_pipeline_status_detail(response):

    if response.status_code != 200:
        ###
        return None
    detail_status = ci_report_process(response)

    return detail_status


def get_pipeline_status_response(token, pipeline_run_id=None):
    headers = {"Content-Type": "application/json", "X-Auth-Token": token}

    # 有pipeline_run_id时获取指定执行时的流水线执行信息，没有时返回最新一次的流水线执行信息
    if pipeline_run_id:
        pipeline_run_url = f"https://cloudpipeline-ext.{REGION}.myhuaweicloud.com/v5/{PROJECT_ID}/api/pipelines/{PIPELINE_ID}/pipeline-runs/detail"
        params = {"pipeline_run_id": pipeline_run_id}
        # print("======= url, ", pipeline_run_url)
        # print("======= params, ", params)
        # print("======= headers, ", headers)
        response = requests.get(url=pipeline_run_url,
                                headers=headers, params=params, verify=False)
    else:
        pipeline_run_url = f"https://cloudpipeline-ext.{REGION}.myhuaweicloud.com/v5/{PROJECT_ID}/api/pipelines/{PIPELINE_ID}/pipeline-runs/detail"
        response = requests.get(url=pipeline_run_url,
                                headers=headers, verify=False)

    return response


def waiting_pipeline_finish(token, pipeline_run_id=None):
    i = 0
    while i < 100:
        response = get_pipeline_status_response(token, pipeline_run_id)
        # status = response.json().get("status")
        # if status == "RUNNING":
        result, detail = get_ci_report_process(response)
        if not detail:
            print("pipeline is running, waiting...")
            time.sleep(30)
            i += 1
            continue
        return result, detail


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline_run_id", type=str,
                        default="dcfe923d4c3e49a68203365215556af1")
    parser.add_argument("--merge_id", type=str,
                        help="MR Id or PR id", default="58")
    args, _ = parser.parse_known_args()
    token = get_token()
    status, detail = waiting_pipeline_finish(
        token, pipeline_run_id=args.pipeline_run_id)
    if detail:
        print("指定job已执行完成")
    else:
        print("部分job未执行完成，超时停止该任务")

