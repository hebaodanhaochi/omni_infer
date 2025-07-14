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
                       "Mock_Model": "冒烟"}


class GiteePrPiplineLabel(Enum):
    RUNNING = "gate_running"
    SUCCESS = "gate_pass"
    FAILED = "gate_fail"


class GiteeProcess:
    def __init__(self):
        self.access_token = "2472719c099476ac84eae6fda5595d1c"
        self.repo_owner = "omniai"
        self.repo_name = "omniinfer"
        self.headers = {"Content-Type": "application/json",
                        "Authorization": f"token {self.access_token}"}


class GiteePrLabelProcess(GiteeProcess):
    def __init__(self, label_name, pr_id):
        super(GiteePrLabelProcess, self).__init__()
        self.label_name = label_name
        self.pr_id = pr_id

    def get(self):
        url = f"https://gitee.com/api/v5/repos/{self.repo_owner}/{self.repo_name}/pulls/{self.pr_id}/labels"
        response = requests.get(url=url, headers=self.headers, verify=False)
        return response

    def search_existed(self):
        get_response = self.get()
        if get_response.status_code != 200:
            return False
        for label_info in get_response.json():
            if label_info.get("name") == self.label_name:
                return True
        return False

    def add(self):
        url = f"https://gitee.com/api/v5/repos/{self.repo_owner}/{self.repo_name}/pulls/{self.pr_id}/labels"
        if isinstance(self.label_name, list):
            body = self.label_name
        else:
            body = [str(self.label_name)]
        print(f"添加标签: {body}")
        response = requests.post(
            url=url, headers=self.headers, data=json.dumps(body), verify=False)
        print(f"添加标签状态: {response.status_code}, {url}")
        return response

    def delete(self):
        url = f"https://gitee.com/api/v5/repos/{self.repo_owner}/{self.repo_name}/pulls/{self.pr_id}/labels/{quote(self.label_name)}"
        print(f"删除标签: {self.label_name}")
        response = requests.delete(url=url, headers=self.headers, verify=False)
        print(f"删除标签状态: {response.status_code}, {url}")
        return response

    def change(self, new_label):
        print(f"修改标签: {self.label_name} -> {new_label}")
        self.delete()
        GiteePrLabelProcess(new_label, self.pr_id).add()


class GiteePrCommentProcess(GiteeProcess):
    def __init__(self, pr_id):
        super(GiteePrCommentProcess, self).__init__()
        self.pr_id = pr_id

    def add(self, commit_content):
        url = f"https://gitee.com/api/v5/repos/{self.repo_owner}/{self.repo_name}/pulls/{self.pr_id}/comments"
        comment_body = {
            "body": commit_content
        }
        response = requests.post(
            url=url, headers=self.headers, data=json.dumps(comment_body), verify=False)
        print(f"发送评论状态: {response.status_code}, {url}")
        return response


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

    return all([(x == "COMPLETED" or x == "UNSELECTED") for x in result_dict.values()]), table_str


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


def add_running_label_to_pr(merge_id):
    # 流水线开始时把执行中状态的label加到gitee pr中
    if GiteePrLabelProcess(GiteePrPiplineLabel.FAILED.value, merge_id).search_existed():
        GiteePrLabelProcess(
            GiteePrPiplineLabel.FAILED.value, merge_id).delete()
    if GiteePrLabelProcess(GiteePrPiplineLabel.SUCCESS.value, merge_id).search_existed():
        GiteePrLabelProcess(
            GiteePrPiplineLabel.SUCCESS.value, merge_id).delete()
    pr_label = GiteePrLabelProcess(GiteePrPiplineLabel.RUNNING.value, merge_id)
    pr_label.add()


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


def send_gitee_comment_and_change_label(merge_id, pipeline_run_id, status, status_detail):
    pipline_url = f"https://devcloud.{REGION}.huaweicloud.com/cicd/project/{PROJECT_ID}/pipeline/detail/{PIPELINE_ID}/{pipeline_run_id}"

    commit_process = GiteePrCommentProcess(merge_id)

    if status:
        commit_process.add(
            f'''流水线执行完成！[任务链接({pipeline_run_id})]({pipline_url})\n{status_detail}''')
        label = GiteePrPiplineLabel.SUCCESS.value
    else:
        commit_process.add(
            f'''流水线执行失败！[任务链接({pipeline_run_id})]({pipline_url})\n{status_detail}''')
        label = GiteePrPiplineLabel.FAILED.value

    running_pr_label = GiteePrLabelProcess(
        GiteePrPiplineLabel.RUNNING.value, merge_id)
    if running_pr_label.search_existed():
        running_pr_label.change(label)
    else:
        print(
            f"WARNING! 流水线执行完成，但是当前pr label似乎与预期不一致，{GiteePrPiplineLabel.RUNNING.value}并不存在！")
        GiteePrLabelProcess(label, merge_id).add()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline_run_id", type=str,
                        default="dcfe923d4c3e49a68203365215556af1")
    parser.add_argument("--merge_id", type=str,
                        help="MR Id or PR id", default="58")
    args, _ = parser.parse_known_args()
    print("开始添加标签扫描任务状态过程...")
    add_running_label_to_pr(args.merge_id)
    token = get_token()
    status, detail = waiting_pipeline_finish(
        token, pipeline_run_id=args.pipeline_run_id)
    send_gitee_comment_and_change_label(
        args.merge_id, args.pipeline_run_id, status, detail)
