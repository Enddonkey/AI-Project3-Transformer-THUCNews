# coding: UTF-8
import argparse
import contextlib
import json
import os
import random
import re
import string
import sys
import time
from importlib import import_module

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from metrics_utils import accuracy_score, classification_report, confusion_matrix
from utils import MAX_VOCAB_SIZE, PAD, UNK, build_iterator, get_time_dif


PUNCTUATION_RE = re.compile(
    "[" + re.escape(string.punctuation) + r"\s"
    r"，。！？；：、“”‘’（）《》【】「」『』〔〕—…·￥"
    r"０１２３４５６７８９"
    r"]+"
)


def preprocess_text(text):
    return PUNCTUATION_RE.sub("", text)


def tokenize(text):
    return [char for char in text]


def build_vocab_from_file(file_path, preprocess=False):
    vocab_dic = {}
    with open(file_path, "r", encoding="UTF-8") as f:
        for line in tqdm(f, desc="Building vocab"):
            line = line.strip()
            if not line:
                continue
            content = line.split("\t", 1)[0]
            if preprocess:
                content = preprocess_text(content)
            for word in tokenize(content):
                vocab_dic[word] = vocab_dic.get(word, 0) + 1
    vocab_list = sorted(vocab_dic.items(), key=lambda x: x[1], reverse=True)[:MAX_VOCAB_SIZE]
    vocab_dic = {word_count[0]: idx for idx, word_count in enumerate(vocab_list)}
    vocab_dic.update({UNK: len(vocab_dic), PAD: len(vocab_dic) + 1})
    return vocab_dic


def load_labeled_dataset(path, vocab, pad_size=32, preprocess=False, keep_original=False):
    contents = []
    with open(path, "r", encoding="UTF-8") as f:
        for index, line in enumerate(tqdm(f, desc=f"Loading {os.path.basename(path)}")):
            line = line.strip()
            if not line:
                continue
            content, label = line.rsplit("\t", 1)
            original_content = content
            if preprocess:
                content = preprocess_text(content)
            token = tokenize(content)
            seq_len = len(token)
            if pad_size:
                if len(token) < pad_size:
                    token.extend([PAD] * (pad_size - len(token)))
                else:
                    token = token[:pad_size]
                    seq_len = pad_size
            words_line = [vocab.get(word, vocab.get(UNK)) for word in token]
            item = (words_line, int(label), seq_len)
            if keep_original:
                item = (words_line, int(label), seq_len, original_content, index)
            contents.append(item)
    return contents


def tensorize(datas, device):
    x = torch.LongTensor([item[0] for item in datas]).to(device)
    y = torch.LongTensor([item[1] for item in datas]).to(device)
    seq_len = torch.LongTensor([item[2] for item in datas]).to(device)
    return (x, seq_len), y


def iter_metadata(dataset, batch_size, device):
    for start in range(0, len(dataset), batch_size):
        batch = dataset[start:start + batch_size]
        texts, labels = tensorize(batch, device)
        yield texts, labels, batch


def evaluate(config, model, data_iter, test=False):
    model.eval()
    loss_total = 0.0
    predict_all = np.array([], dtype=int)
    labels_all = np.array([], dtype=int)
    with torch.no_grad():
        for texts, labels in tqdm(data_iter, desc="Evaluating"):
            outputs = model(texts)
            loss = F.cross_entropy(outputs, labels)
            loss_total += float(loss.item())
            labels_np = labels.data.cpu().numpy()
            predic = torch.max(outputs.data, 1)[1].cpu().numpy()
            labels_all = np.append(labels_all, labels_np)
            predict_all = np.append(predict_all, predic)

    acc = accuracy_score(labels_all, predict_all)
    avg_loss = loss_total / max(len(data_iter), 1)
    if test:
        report = classification_report(labels_all, predict_all, target_names=config.class_list, digits=4)
        confusion = confusion_matrix(labels_all, predict_all, labels=list(range(len(config.class_list))))
        return acc, avg_loss, report, confusion
    return acc, avg_loss


def collect_predictions(config, model, dataset):
    labels_all = []
    predict_all = []
    records = []
    model.eval()
    with torch.no_grad():
        for texts, labels, batch in tqdm(
            iter_metadata(dataset, config.batch_size, config.device),
            total=(len(dataset) + config.batch_size - 1) // config.batch_size,
            desc="Collecting predictions",
        ):
            outputs = model(texts)
            predic = torch.max(outputs.data, 1)[1].cpu().numpy()
            labels_np = labels.data.cpu().numpy()
            for item, label, pred in zip(batch, labels_np, predic):
                labels_all.append(int(label))
                predict_all.append(int(pred))
                records.append({
                    "index": int(item[4]),
                    "content": item[3],
                    "true": int(label),
                    "pred": int(pred),
                })
    return labels_all, predict_all, records


def write_misclassified(path, records, class_list):
    wrong = [record for record in records if record["true"] != record["pred"]]
    with open(path, "w", encoding="UTF-8") as f:
        f.write("index\ttrue_id\ttrue_label\tpred_id\tpred_label\tcontent\n")
        for record in wrong:
            f.write(
                f"{record['index']}\t{record['true']}\t{class_list[record['true']]}"
                f"\t{record['pred']}\t{class_list[record['pred']]}\t{record['content']}\n"
            )
    return wrong


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def run_task(task_name, preprocess, args):
    dataset = "THUCNews"
    model_name = "Transformer"
    x = import_module("models." + model_name)
    config = x.Config(dataset, "random")
    config.num_epochs = args.epochs
    config.batch_size = args.batch_size
    if args.pad_size:
        config.pad_size = args.pad_size

    print(f"\n===== {task_name} =====")
    print(f"Preprocessing: {preprocess}")
    print(f"Device: {config.device}")
    start_time = time.time()
    vocab = build_vocab_from_file(config.train_path, preprocess=preprocess)
    train_data = load_labeled_dataset(config.train_path, vocab, config.pad_size, preprocess=preprocess)
    dev_data = load_labeled_dataset(config.dev_path, vocab, config.pad_size, preprocess=preprocess)
    test_data = load_labeled_dataset(
        config.test_path, vocab, config.pad_size, preprocess=preprocess, keep_original=True
    )
    train_iter = build_iterator(train_data, config, False)
    dev_iter = build_iterator(dev_data, config, False)
    test_iter = build_iterator(test_data, config, False)
    print("Data loading time:", get_time_dif(start_time))

    config.n_vocab = len(vocab)
    model = x.Model(config).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    total_batch = 0
    epoch_history = []
    train_start = time.time()
    for epoch in range(config.num_epochs):
        print(f"Epoch [{epoch + 1}/{config.num_epochs}]")
        model.train()
        last_loss = 0.0
        last_acc = 0.0
        for trains, labels in tqdm(train_iter, desc="Training"):
            outputs = model(trains)
            model.zero_grad()
            loss = F.cross_entropy(outputs, labels)
            loss.backward()
            optimizer.step()
            total_batch += 1
            last_loss = float(loss.item())
            predic = torch.max(outputs.data, 1)[1].cpu().numpy()
            last_acc = accuracy_score(labels.data.cpu().numpy(), predic)
        dev_acc, dev_loss = evaluate(config, model, dev_iter)
        epoch_history.append({
            "epoch": epoch + 1,
            "train_loss": last_loss,
            "train_acc": last_acc,
            "dev_loss": float(dev_loss),
            "dev_acc": float(dev_acc),
        })
        print(
            "Iter: {0:>6}, Train Loss: {1:>5.2f}, Train Acc: {2:>6.2%}, "
            "Val Loss: {3:>5.2f}, Val Acc: {4:>6.2%}, Time: {5}".format(
                total_batch, last_loss, last_acc, dev_loss, dev_acc, get_time_dif(train_start)
            )
        )

    test_acc, test_loss, test_report, test_confusion = evaluate(config, model, test_iter, test=True)
    labels_all, predict_all, records = collect_predictions(config, model, test_data)
    misclassified_path = os.path.join(args.output_dir, f"{task_name}.misclassified")
    wrong = write_misclassified(misclassified_path, records, config.class_list)
    print("Testing:")
    print("Test Loss: {0:>5.2f}, Test Acc: {1:>6.2%}".format(test_loss, test_acc))
    print("Precision, Recall and F1-Score...")
    print(test_report)
    print("Confusion Matrix...")
    print(test_confusion)
    print(f"Misclassified samples: {len(wrong)}")
    print(f"Misclassified file: {misclassified_path}")

    return {
        "task": task_name,
        "preprocess": preprocess,
        "vocab_size": len(vocab),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "confusion_matrix": test_confusion.tolist(),
        "classification_report": test_report,
        "misclassified_path": misclassified_path,
        "misclassified_count": len(wrong),
        "epochs": epoch_history,
        "records": records,
        "labels": labels_all,
        "predictions": predict_all,
        "class_list": config.class_list,
    }


def compare_tasks(task_a, task_b, output_dir):
    wrong_a = {r["index"]: r for r in task_a["records"] if r["true"] != r["pred"]}
    wrong_b = {r["index"]: r for r in task_b["records"] if r["true"] != r["pred"]}
    fixed_by_b = [wrong_a[i] for i in sorted(set(wrong_a) - set(wrong_b))[:3]]
    hurt_by_b = [wrong_b[i] for i in sorted(set(wrong_b) - set(wrong_a))[:3]]
    comparison = {
        "task_a_acc": task_a["test_acc"],
        "task_b_acc": task_b["test_acc"],
        "accuracy_delta_b_minus_a": task_b["test_acc"] - task_a["test_acc"],
        "fixed_by_preprocessing": fixed_by_b,
        "hurt_by_preprocessing": hurt_by_b,
    }
    with open(os.path.join(output_dir, "comparison.json"), "w", encoding="UTF-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    return comparison


def save_summary(task_a, task_b, comparison, output_dir):
    summary = {
        "taskA": {k: v for k, v in task_a.items() if k not in {"records", "labels", "predictions"}},
        "taskB": {k: v for k, v in task_b.items() if k not in {"records", "labels", "predictions"}},
        "comparison": comparison,
    }
    with open(os.path.join(output_dir, "results_summary.json"), "w", encoding="UTF-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--pad-size", type=int, default=32)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    log_path = os.path.join(args.output_dir, "experiment.log")
    with open(log_path, "w", encoding="UTF-8") as log_file:
        with contextlib.redirect_stdout(Tee(log_file)):
            print(f"Experiment log: {log_path}")
            task_a = run_task("taskA", preprocess=False, args=args)
            set_seed(args.seed)
            task_b = run_task("taskB", preprocess=True, args=args)
            comparison = compare_tasks(task_a, task_b, args.output_dir)
            save_summary(task_a, task_b, comparison, args.output_dir)
            print("\n===== Comparison =====")
            print(f"Task A accuracy: {comparison['task_a_acc']:.4%}")
            print(f"Task B accuracy: {comparison['task_b_acc']:.4%}")
            print(f"Delta B - A: {comparison['accuracy_delta_b_minus_a']:.4%}")


class Tee:
    def __init__(self, file_obj):
        self.file_obj = file_obj

    def write(self, data):
        sys.__stdout__.write(data)
        self.file_obj.write(data)
        self.file_obj.flush()
        return len(data)

    def flush(self):
        sys.__stdout__.flush()
        self.file_obj.flush()


if __name__ == "__main__":
    main()
