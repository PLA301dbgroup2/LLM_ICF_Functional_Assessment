from langchain_openai import ChatOpenAI
from rich import print
from rich.console import Console
import time, json, re, argparse
from tqdm import tqdm
from datetime import datetime
from scipy import stats

llm_qwq = ChatOpenAI(
    model_name = "",
    base_url = "",
    api_key = ""
)

llm_tune = ChatOpenAI(
    model_name = "",
    base_url = "",
    api_key = ""
)

llm_icf = ChatOpenAI(
    model_name = "",
    base_url = "",
    api_key = ""
)

llm_quan = ChatOpenAI(
    model_name = "",
    base_url = "",
    api_key = ""
)

llm_aug = ChatOpenAI(
    model_name = "",
    base_url = "",
    api_key = ""
)

console = Console()

# 通用json解析器
def json_parser(text: str) -> dict:
    pattern = r"\`\`\`json(.*?)\`\`\`"
    matches = re.findall(pattern, text, re.DOTALL)
    if len(matches) == 0:
        # 有的大模型返回的结果只有字典，没有json标识
        low_pattern = r'\{.*?\}'
        matches = re.findall(low_pattern, text, re.DOTALL)
    # 需要对使用单引号返回键值对的字符串进行处理，同时又要防止字符串中的单引号被直接替换
    quote_pattern = r"'([^']+)':\s*'(.*?)'"
    def replace_match(match):
        key = match.group(1)
        value = match.group(2)
        return f'"{key}":"{value}"'
    try:
        fixed_str = re.sub(quote_pattern, replace_match, matches[0])
        message_dict = json.loads(fixed_str)
    except:
        try:
            message_dict = json.loads(matches[0].replace("'", '"'))
        except:
            message_dict = json.loads(matches[0])
    return message_dict

def evaluate_group(file_path: str, model_name: str):
    with open(file_path, "r", encoding='utf-8') as f:
        data = json.load(f)

    output_path = f"/result/group/group_{model_name}_{datetime.now().strftime('%m-%d_%H-%M-%S')}.json"
    output_console_path = f"/result/group/group_console_{model_name}_{datetime.now().strftime('%m-%d_%H-%M-%S')}.json"

    evaluation_result = {"evaluation_data": data, "evaluation_details": []}

    correct = 0
    set_wrong = 0
    item_wrong = 0
    ave = 0
    console_output = []
    top3 = 0
    top5 = 0
    top10 = 0
    top15 = 0

    for i in tqdm(range(len(data))):
        test_data = data[i]
        try:
            details = {"evaluation_status": "正常", "id": test_data['id']}
            start_time = time.time()
            if model_name == "icf":
                result = llm_icf.invoke([
                    ("system", test_data['conversations'][0]['value']),
                    ("user", test_data['conversations'][1]['value'])
                ])
            elif model_name == "qwq":
                result = llm_qwq.invoke([
                    ("system", test_data['conversations'][0]['value']),
                    ("user", test_data['conversations'][1]['value'])
                ])
            elif model_name == "tune":
                result = llm_tune.invoke([
                    ("system", test_data['conversations'][0]['value']),
                    ("user", test_data['conversations'][1]['value'])
                ])
            elif model_name == "quan":
                result = llm_quan.invoke([
                    ("system", test_data['conversations'][0]['value']),
                    ("user", test_data['conversations'][1]['value'])
                ])
            elif model_name == "aug":
                result = llm_aug.invoke([
                    ("system", test_data['conversations'][0]['value']),
                    ("user", test_data['conversations'][1]['value'])
                ])


            details['model_generate_spend_time'] = time.time() - start_time
            details['model_primary_content'] = result.content
            details['model_generate_spend_tokens'] = result.usage_metadata
            gold_result = json_parser(test_data['conversations'][2]['value'])
            details['human_result'] = gold_result

            try:
                model_result = json_parser(result.content)
            except:
                model_result = {}
            details['model_result'] = model_result

            details['correspondence'] = 0

            if model_result == {}:
                details['evaluation_status'] = "错误"
                tmp = [details['id'], details['evaluation_status']]
                console_output.append(tmp)
                evaluation_result['evaluation_details'].append(details)
                continue

            details['index_num'] = len(gold_result['priority'])
            details['model_index_num'] = len(model_result['priority'])

            details['evaluation_status'] = "正常"
            if gold_result['group'] != model_result['group']:
                details['evaluation_status'] = "组套" # 组套选择不一致
                set_wrong += 1
            else:
                for j in model_result['priority']:
                    if j not in gold_result['priority']:
                        details['evaluation_status'] = "条目" # 存在条目不一致的情况
                if details['evaluation_status'] == "正常":
                    correct += 1
                else:
                    item_wrong += 1

            if True:
                details['wrong_format_num'] = abs(details['index_num'] - details['model_index_num'])
                details['index_wrong_rate'] = details['wrong_format_num'] / details['index_num']

                if len(model_result['priority']) < len(gold_result['priority']):
                    for j in gold_result['priority']:
                        if j not in model_result['priority']:
                            model_result['priority'].append(j)

                if len(model_result['priority']) > len(gold_result['priority']):
                    model_result['priority'] = model_result['priority'][:len(gold_result['priority'])]

                cnt = 0
                for j in range(3):
                    if gold_result['priority'][j] in model_result['priority'][:3]:
                        cnt += 1
                details['top3_correct'] = cnt
                top3 += cnt
                cnt = 0
                for j in range(5):
                    if gold_result['priority'][j] in model_result['priority'][:5]:
                        cnt += 1
                details['top5_correct'] = cnt
                top5 += cnt
                cnt = 0
                for j in range(10):
                    if gold_result['priority'][j] in model_result['priority'][:10]:
                        cnt += 1
                details['top10_correct'] = cnt
                top10 += cnt
                cnt = 0
                for j in range(15):
                    if gold_result['priority'][j] in model_result['priority'][:15]:
                        cnt += 1
                details['top15_correct'] = cnt
                top15 += cnt
                if details['evaluation_status'] != "组套":
                    k, p = stats.kendalltau(gold_result['priority'], model_result['priority'])
                    details['correspondence'] = k
                else:
                    details['correspondence'] = 0


            tmp = [details['id'], details['evaluation_status'],
                   details['top3_correct'], details['top5_correct'], details['top10_correct'], details['top15_correct'],
                   round(details['correspondence'], 3), details['wrong_format_num'], details['index_num']]
            console_output.append(tmp)

            evaluation_result['evaluation_details'].append(details)
        except:
            console.print_exception(show_locals=True)
            print(f"编号{test_data['id']}评估出现未知错误，评估停止！")
            break
    # 最后统计指标
    mean_generate_time = 0  # 统计生成时间
    mean_wrong_index_rate = 0  # 统计指标格式错误比例
    mean_correspondence = 0  # 统计相关性
    cnt = 0

    for result in evaluation_result['evaluation_details']:
        if result['evaluation_status'] != "错误":
            mean_generate_time += result['model_generate_spend_time']
            mean_correspondence += result['correspondence']
            mean_wrong_index_rate += result['index_wrong_rate']
            cnt += 1

    if cnt > 0:
        evaluation_result['mean_generate_time'] = mean_generate_time / cnt
        evaluation_result['mean_wrong_index_rate'] = mean_wrong_index_rate / cnt
        evaluation_result['mean_correspondence'] = mean_correspondence / cnt

    # 输出json格式的统计结果（包括大模型回答原文本和解析结果）
    with open(output_path, "w", encoding='utf-8') as f:
        json.dump(evaluation_result, f, ensure_ascii=False, indent=4)

    # 输出测试集每一个样本的简要统计信息（组套选择是否正确，组套内topN条目重合数量，错误条目数，总条目数）
    with open(output_console_path, "w", encoding='utf-8') as f2:
        print(console_output, file = f2)
        print(f"correct:{correct}, set_wrong:{set_wrong}, item_wrong:{item_wrong}", file = f2)
        print(evaluation_result['mean_correspondence'], file = f2)
        print(f"top3:{top3}, top5:{top5}, top10:{top10}, top15:{top15}", file = f2)

# 使用传入的文本测试指定模型的ICF条目评分情况
def evaluate_score(file_path: str, model_name: str):
    with open(file_path, "r", encoding='utf-8') as f:
        data = json.load(f)

    output_path = f"/result/score/score_{model_name}_{datetime.now().strftime('%m-%d_%H-%M-%S')}.json"
    # 需要为功能障碍评分寻找合适的指标，首先需要把内容都存下来，
    # 考虑不使用jsonl格式，直接用字典存储结果，最后存入json文件中，
    # 这样操作需要做好try-except保证数据存储，因为大模型容易出错！
    evaluation_result = {"evaluation_data": data, "evaluation_details": []}

    for i in tqdm(range(len(data))):
        test_data = data[i]
        try:
            details = {"evaluation_status": "正常", "id": test_data['id']}
            start_time = time.time()
            if model_name == "icf":
                result = llm_icf.invoke([
                    ("system", test_data['conversations'][0]['value']),
                    ("user", test_data['conversations'][1]['value'])
                ])
            elif model_name == "qwq":
                result = llm_qwq.invoke([
                    ("system", test_data['conversations'][0]['value']),
                    ("user", test_data['conversations'][1]['value'])
                ])
            elif model_name == "tune":
                result = llm_tune.invoke([
                    ("system", test_data['conversations'][0]['value']),
                    ("user", test_data['conversations'][1]['value'])
                ])
            elif model_name == "quan":
                result = llm_quan.invoke([
                    ("system", test_data['conversations'][0]['value']),
                    ("user", test_data['conversations'][1]['value'])
                ])
            elif model_name == "aug":
                result = llm_aug.invoke([
                    ("system", test_data['conversations'][0]['value']),
                    ("user", test_data['conversations'][1]['value'])
                ])
            # print(result.content)
            details['model_generate_spend_time'] = time.time() - start_time
            details['model_primary_content'] = result.content
            details['model_generate_spend_tokens'] = result.usage_metadata
            gold_result = json_parser(test_data['conversations'][2]['value'])
            details['human_result'] = gold_result
            try:
                model_result = json_parser(result.content)
            except:
                model_result = {}
            details['model_result'] = model_result
            details['bias'] = {}
            details['index_num'] = 0  # 这个是总指标的数目
            # 如果模型返回的结果中漏了某个评分，或者评分指标错误，例如b的key出错，d缺了表现或者能力，这个数目也记录一下
            details['wrong_index_num'] = 0  # 这个是错误格式指标的数目
            details['index_wrong_rate'] = 0  # 这个是错误格式指标的比例
            # 对于b开头的功能障碍，取限定值即可；对于d开头的功能障碍，有两个层面，表现和能力，考虑分为两个指标来计算
            # 这里的bias表示偏移量，用模型返回评分和标准评分取差值，这里取一个最大值为4
            # 这个4的来源为功能障碍完全障碍为4分，没有障碍为0分
            # 注意有个特例是8分或者9分表示未特指或不适用，如果模型与人类答案不符合，直接调为4（否则直接比最大值还大了）
            for key, value in gold_result.items():
                if key in model_result:
                    if "b" in key:
                        score = model_result[key].get('限定值', None)
                        details['index_num'] += 1
                        if score != None:
                            try:
                                if abs(int(value['限定值']) - int(score)) > 4:
                                    details['bias'][key] = 4
                                else:
                                    details['bias'][key] = abs(int(value['限定值']) - int(score))
                            except:
                                # 说明值不能被解析为字符串的数字
                                details['wrong_index_num'] += 1
                                details['bias'][key] = 4
                        else:
                            details['wrong_index_num'] += 1
                            details['bias'][key] = 4
                    else:
                        score_b = model_result[key].get('表现', None)
                        details['index_num'] += 1
                        if score_b != None:
                            try:
                                if abs(int(value['表现']) - int(score_b)) > 4:
                                    details['bias'][f"{key}_表现"] = 4
                                else:
                                    details['bias'][f"{key}_表现"] = abs(int(value['表现']) - int(score_b))
                            except:
                                details['wrong_index_num'] += 1
                                # 说明值不能被解析为字符串的数字
                                details['bias'][f"{key}_表现"] = 4
                        else:
                            details['wrong_index_num'] += 1
                            details['bias'][f"{key}_表现"] = 4
                        score_n = model_result[key].get('能力', None)
                        details['index_num'] += 1
                        if score_n != None:
                            try:
                                if abs(int(value['能力']) - int(score_n)) > 4:
                                    details['bias'][f"{key}_能力"] = 4
                                else:
                                    details['bias'][f"{key}_能力"] = abs(int(value['能力']) - int(score_n))
                            except:
                                details['wrong_index_num'] += 1
                                # 说明值不能被解析为字符串的数字
                                details['bias'][f"{key}_能力"] = 4
                        else:
                            details['wrong_index_num'] += 1
                            details['bias'][f"{key}_能力"] = 4
                else:
                    if "b" in key:
                        details['index_num'] += 1
                        details['wrong_index_num'] += 1
                        details['bias'][key] = 4
                    else:
                        details['index_num'] += 2
                        details['wrong_index_num'] += 2
                        details['bias'][f"{key}_表现"] = 4
                        details['bias'][f"{key}_能力"] = 4
            details['index_wrong_rate'] = details['wrong_index_num'] / details['index_num']
            evaluation_result['evaluation_details'].append(details)
        except Exception as e:
            console.print_exception(show_locals=True)
            print(f"编号{test_data['id']}评估出现未知错误，评估停止！")
            break
    
    # 最后进行指标统计
    mean_generate_time = 0  # 统计生成时间
    mean_wrong_index_rate = 0  # 统计指标格式错误比例
    mean_bias = 0  # 统计评分偏移量
    for result in evaluation_result['evaluation_details']:
        mean_generate_time += result['model_generate_spend_time']
        mean_wrong_index_rate += result['index_wrong_rate']
        bias_list = result['bias'].values()
        mean_bias += sum(bias_list) / len(bias_list)
    evaluation_result['mean_generate_time'] = mean_generate_time / len(evaluation_result['evaluation_details'])
    evaluation_result['mean_wrong_index_rate'] = mean_wrong_index_rate / len(evaluation_result['evaluation_details'])
    evaluation_result['mean_bias'] = mean_bias / len(evaluation_result['evaluation_details'])

    with open(output_path, "w", encoding='utf-8') as f:
        json.dump(evaluation_result, f, ensure_ascii=False, indent=4)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file_path", help="文件路径")
    # 增加模式选项，默认为常规提取
    parser.add_argument("--mode", choices=["group", "score"], default="group", help="测试模式")
    parser.add_argument("--llm", choices=["qwq", "tune", "icf", "quan", "aug"], default="icf", help="模型选择")
    args = parser.parse_args()

    if args.mode == "score":
        evaluate_score(args.file_path, args.llm)
    if args.mode == "group":
        evaluate_group(args.file_path, args.llm)
