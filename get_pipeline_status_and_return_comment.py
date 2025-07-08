import requests
import os
import json
import time
import argparse

REGION = "cn-north-4"    # 北京四
DOMAIN_NAME = "Campaign_Mgmt_2012"
IAM_USER_NAME = "Campaign_Mgmt_2012"
PROJECT_ID = "089220b53fa540198192cad8383cc5ab"    # 持续集成管理系统项目id
PIPELINE_ID = "f57bec82d74e47699b0cd59eed16bd62"    # Omni-Infer-Gate流水线id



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

    response = requests.post(url=token_url, data=json.dumps(token_body), headers=headers)
    print(f"get token response status: {response.status_code}")
    return response.headers.get("X-Subject-Token")


def get_pipeline_status(token, pipeline_run_id=None):
    headers = {"Content-Type": "application/json", "X-Auth-Token": token}

    # 有pipeline_run_id时获取指定执行时的流水线执行信息，没有时返回最新一次的流水线执行信息
    if pipeline_run_id:
        pipeline_run_url = f"https://cloudpipeline-ext.{REGION}.myhuaweicloud.com/v5/{PROJECT_ID}/api/pipelines/{PIPELINE_ID}/pipeline-runs/detail"
        params = {"pipeline_run_id": pipeline_run_id}
        print("======= url, ", pipeline_run_url)
        print("======= params, ", params)
        print("======= headers, ", headers)
        response = requests.get(url=pipeline_run_url, headers=headers, params=params, verify=False)
    else:
        pipeline_run_url = f"https://cloudpipeline-ext.{REGION}.myhuaweicloud.com/v5/{PROJECT_ID}/api/pipelines/{PIPELINE_ID}/pipeline-runs/detail"
        response = requests.get(url=pipeline_run_url, headers=headers, verify=False)

    if response.status_code != 200:
        return

    pipeline_return_status = response.json().get("status")

    return pipeline_return_status


def waiting_pipeline_finish(token, pipeline_run_id=None):
    i = 0
    while i < 100:
        status = get_pipeline_status(token, pipeline_run_id)
        if status == "RUNNING":
            print("pipeline is running, waiting...")
            time.sleep(30)
            i += 1
            continue
        return status


def send_gitee_comment(merge_id, pipeline_run_id, status):
    gitee_url = f"https://gitee.com/api/v5/repos/omniai/omniinfer/pulls/{merge_id}/comments"
    headers = {"Content-Type": "application/json"}
    access_token = "2472719c099476ac84eae6fda5595d1c"

    pipline_url = f"https://devcloud.{REGION}.huaweicloud.com/cicd/project/{PROJECT_ID}/pipeline/detail/{PIPELINE_ID}/{pipeline_run_id}"

    if status == "COMPLETED":
        comment_body = {
            "access_token": access_token,
            "body": f'''流水线执行成功！任务链接：{pipline_url}'''
        }
    elif status == "FAILED":
        comment_body = {
            "access_token": access_token,
            "body": f'''流水线执行失败！任务链接：{pipline_url}'''
        }
    else:
        #####
        return

    response = requests.post(url=gitee_url, data=json.dumps(comment_body), headers=headers, verify=False)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline_run_id", type=str)
    parser.add_argument("--merge_id", type=str, help="MR Id or PR id")
    args, _ = parser.parse_known_args()
    token = get_token()
    status = waiting_pipeline_finish(token, pipeline_run_id=args.pipeline_run_id)
    send_gitee_comment(args.merge_id, args.pipeline_run_id, status)
