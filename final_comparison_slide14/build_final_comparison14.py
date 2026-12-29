"""Build slide-14 comparison from frozen results; no training or evaluation."""
import csv
import os
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

BASE=Path(os.environ.get('COURSEWORK_ROOT', Path(__file__).resolve().parents[1])).expanduser().resolve()
VOICE=BASE/'Voice/data'; AUDIO=VOICE/'cnn_cv_selected34_v1'; AT=AUDIO/'final_test'
PH=BASE/'Phishing_Enrichment/data'; TAB=PH/'catboost_seed44_v1'
OUT=Path(os.environ.get('COMPARISON_OUT', BASE/'final_comparison_slide14'))
NAMES=['Исходный','+ ручное','+ малая синтетика','+ ручное + малая синтетика',
       '+ полная синтетика','+ ручное + полная синтетика']

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def avg(a): return st.mean(a)
def sd(a): return st.stdev(a) if len(a)>1 else 0.
def dump(p,obj): p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def write(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def vals(rows,k): return [float(r[k]) for r in rows]

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'report.md').exists() and '--refresh-generated' not in sys.argv:
        raise FileExistsError('Report exists; use --refresh-generated only for this generated report')
    af=read(AUDIO/'fold_metrics.csv'); at=read(AT/'test_metrics.csv'); an=read(AT/'noise_metrics.csv')
    tf=read(TAB/'validation_metrics.csv'); tt=read(TAB/'test_metrics.csv'); tn=read(TAB/'noise_fold_means.csv')
    atest=read(VOICE/'cv5_speaker/heldout_test.csv'); ttest=read(PH/'training_ready_v2/heldout_test.csv')
    audio_val=[read(VOICE/'experiment_plans'/f'fold_{f}_validation.csv') for f in range(1,6)]
    tab_val=[read(PH/'training_ready_v2'/f'fold_{f}/validation.csv') for f in range(1,6)]
    features=[c for c in ttest[0] if c!='Result']
    groups=lambda rs: len({tuple(r[c] for c in features) for r in rs})
    output=[]
    for kind in ['audio','tabular']:
        for v in range(1,7):
            if kind=='audio':
                cv=[r for r in af if int(r['variant'])==v]; test=[r for r in at if int(r['variant'])==v]
                noise=[r for r in an if int(r['variant'])==v and float(r['noise_std'])==.5]
                cvf=vals(cv,'macro_f1'); f1=vals(test,'macro_f1'); auc=vals(test,'macro_auc'); loss=vals(test,'bce')
                drop=vals(noise,'f1_drop'); times=vals(cv,'seconds'); sizes=vals(cv,'train_count')
                mem=''; test_n=len(atest); ng=len({r['actor'] for r in atest}); noise_scope='test: sigma 0.5'
            else:
                cv=[r for r in tf if int(r['experiment'])==v]; test=[r for r in tt if int(r['experiment'])==v]
                noise=[r for r in tn if int(r['experiment'])==v and float(r['rate'])==.2]
                cvf=vals(cv,'f1'); f1=vals(test,'f1'); auc=vals(test,'roc_auc'); loss=vals(test,'log_loss')
                drop=vals(noise,'f1_drop'); times=vals(cv,'seconds'); sizes=vals(cv,'train')
                mem=avg(vals(cv,'peak_rss_bytes'))/1024**2; test_n=len(ttest); ng=groups(ttest); noise_scope='validation: 20% признаков'
            assert len(cv)==len(test)==len(noise)==5
            output.append(dict(dataset=kind,variant=v,name=NAMES[v-1],train_min=int(min(sizes)),train_max=int(max(sizes)),
                cv_f1_mean=avg(cvf),cv_f1_sd=sd(cvf),test_n=test_n,test_groups_or_vectors=ng,
                test_f1_mean=avg(f1),test_f1_sd=sd(f1),test_auc_mean=avg(auc),test_loss_mean=avg(loss),
                noise_scope=noise_scope,noise_f1_drop=avg(drop),seconds_mean=avg(times),
                peak_rss_mib_mean_per_fit=mem))
    write(OUT/'comparison.csv',output)
    def table(kind):
        rows=[r for r in output if r['dataset']==kind]
        return '\n'.join(f"| {r['variant']}: {r['name']} | {r['train_min']}–{r['train_max']} | "
            f"{r['cv_f1_mean']:.4f} ± {r['cv_f1_sd']:.4f} | {r['test_f1_mean']:.4f} ± {r['test_f1_sd']:.4f} | "
            f"{r['test_auc_mean']:.4f} | {r['test_loss_mean']:.4f} | {r['noise_f1_drop']:+.4f} | "
            f"{r['seconds_mean']:.1f} |" for r in rows)
    avgroups=[len({r['actor'] for r in rs}) for rs in audio_val]; tvgroups=[groups(rs) for rs in tab_val]
    peak=max(int(r['process_peak_rss_bytes']) for r in af)/1024**3
    tabmem=[r['peak_rss_mib_mean_per_fit'] for r in output if r['dataset']=='tabular']
    report=f'''# Итоговое сравнение по слайду 14

Источник чисел — сохранённые результаты CNN и CatBoost; новый fit или подбор не выполнялись. Все значения ниже — среднее по пяти фиксированным моделям; ± — выборочное SD, не независимая ошибка среднего. F1 аудио — macro по 8 меткам, F1 таблиц — положительный класс «фишинг»; напрямую сравнивать эти числа между задачами нельзя.

## Аудио — CNN

Отложенный test: {len(atest)} записей, {len({r['actor'] for r in atest})} актёров. Внешние CV-фолды: {', '.join(map(str,map(len,audio_val)))} записей; групп актёров: {', '.join(map(str,avgroups))}. Ручное: 200; синтетика: 200 или 3000. Число train включает добавленные данные.

| Вариант | Train, min–max | CV F1 ± SD | Test F1 ± SD | Test AUC | Test BCE | ΔF1 шум | с/запуск |
|---|---:|---:|---:|---:|---:|---:|---:|
{table('audio')}

ΔF1 = чистый F1 минус F1 при Gaussian sigma=0.5 на нормализованных спектрограммах test. Время включает внутренний подбор эпохи, refit и оценку. Общий пик RSS процесса {peak:.2f} GiB, не отдельный пик каждого фолда. CPU, 4 потока, batch 32, seed 42.

На чистом RAVDESS максимальный средний Macro F1 у варианта 1 (0.4350); ручное (2) и совместное (4, 6) его не превзошли. При sigma=0.5 у варианта 5 F1=0.2570 против 0.1526 у варианта 1, но обучение дороже. Это не проверка реального акустического шума. RAVDESS имеет одну метку на запись: результаты не доказывают качество распознавания двух эмоций. Ручная выборка использовалась при пилотном подборе, а метки Qwen — цели промптов, не независимая разметка. По test параметры не менялись.

## Табличные данные — CatBoost

Test: {len(ttest)} строк, {groups(ttest)} уникальных векторов признаков. CV validation: {', '.join(map(str,map(len,tab_val)))} строк; групп одинаковых векторов: {', '.join(map(str,tvgroups))}. Это не независимые домены: URL/ID сайта недоступны. Ручное пополнение — 100 **приближённо реконструированных** строк, синтетика — 100 или 11055. Число train включает добавленные данные.

| Вариант | Train, min–max | CV F1 ± SD | Test F1 ± SD | Test AUC | Test Log Loss | ΔF1 шум | с/fit |
|---|---:|---:|---:|---:|---:|---:|---:|
{table('tabular')}

ΔF1 = падение на **validation**, при случайной замене 20% категориальных признаков; усреднено по повторам и фолдам. Это не test-noise и не аналог аудиосигмы. Средний пик RSS отдельных процессов по вариантам: {', '.join(f'{x:.1f}' for x in tabmem)} MiB; включает загрузку и библиотеки. Время — fit CatBoost, 486 деревьев, seed 44, 4 потока.

На test вариант 3 дал F1 0.9391 против 0.9380 у исходного (разница около 0.0011); это малое различие, не доказательство выигрыша. Ручной вариант 2 дал 0.9356, совместный малый 4 — 0.9365. Полные варианты 5 и 6 дали 0.9298 и 0.9323 и потребовали больше времени. Для выбора способа при равном числе добавлений сравнивайте 2 и 3. Реконструкция части полей по донору того же класса может исказить результат. При подготовке удалены совпадения development с test по признакам; метки test для очистки не применялись. Test уже оценён, не использовать для подбора.

## Интерпретация и ограничения

- Сравнивайте варианты внутри одной задачи, на одинаковых отложенных примерах. Контроль объёма: варианты 2 и 3 добавляют одинаковое число примеров. Полная синтетика добавляет больше данных, поэтому эффекты объёма и способа смешаны.
- Аудио: групповой bootstrap по пяти тестовым актёрам есть в `final_test/paired_bootstrap.json`. Для CatBoost выполнен парный bootstrap по 1 152 группам одинаковых признаков: `Phishing_Enrichment/data/catboost_seed44_v1/paired_bootstrap/`. В обоих расчётах 2 000 повторов и фиксированные модели; независимость табличных групп по доменам не подтверждена.
- Для CV SD описывает разброс зависимых фолдов. Многократный подбор на данных разработки может давать оптимистичную оценку CV.
- При реальном применении ручное пополнение оценивают на независимой целевой разметке; синтетику добавляют при подтверждённом выигрыше на целевых данных или устойчивости с учётом затрат. Совместный вариант оправдан только при дополнительном выигрыше относительно более простого.
- Полные времена ручного сбора, разметки и генерации не зафиксированы: приведённое время не включает их. Неизвестные затраты не оценивались задним числом. Для 2970 аудиофайлов seed генерации не записан; это ограничение воспроизводимости синтеза, а не seed обучения.

## Материалы

- `comparison.csv`: числа обеих задач в машиночитаемом виде.
- Аудио: `{AUDIO}/config.json`, `fold_metrics.csv`, `final_test/summary.csv`, `final_test/test_metrics.csv`, `final_test/noise_summary.csv`, `final_test/per_class_summary.csv`.
- Таблицы: `{TAB}/protocol.json`, `validation_metrics.csv`, `test_metrics.csv`, `noise_fold_means.csv`, `learning_curves/postfit/`.
- Скрипт сборки: `build_final_comparison14.py`. Контрольные суммы входов: `source_hashes.json`.
'''
    (OUT/'report.md').write_text(report,encoding='utf-8')
    sources=[AUDIO/'fold_metrics.csv',AUDIO/'config.json',AT/'test_metrics.csv',AT/'noise_metrics.csv',
             TAB/'validation_metrics.csv',TAB/'test_metrics.csv',TAB/'noise_fold_means.csv',TAB/'protocol.json',
             VOICE/'cv5_speaker/heldout_test.csv',PH/'training_ready_v2/heldout_test.csv']
    dump(OUT/'source_hashes.json',{str(p):sha(p) for p in sources})
    print('Saved',len(output),'rows to',OUT)

if __name__=='__main__': main()
