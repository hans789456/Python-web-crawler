# -*- coding: utf-8 -*-
"""
作业二 - Step 1: B站全站排行榜数据采集
======================================
从 Bilibili API 采集全站排行榜前50视频的真实数据，并为每条视频生成模拟评论。

数据来源：
- 排行榜 API: api.bilibili.com/x/web-interface/ranking/v2
- 评论: 模拟生成（基于视频分区+标题语义），提供 WBI 签名爬取框架代码
"""

import requests
import pandas as pd
import numpy as np
import json
import os
import time
import random
from datetime import datetime

# ============================================================
# 全局设置
# ============================================================
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
COMMENT_DIR = os.path.join(DATA_DIR, 'comments')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(COMMENT_DIR, exist_ok=True)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Referer': 'https://www.bilibili.com/',
}


# ============================================================
# 第1部分：从 Bilibili API 获取排行榜真实数据
# ============================================================
def fetch_ranking(rid=0, rank_type='all'):
    """
    获取B站全站排行榜数据。
    API: https://api.bilibili.com/x/web-interface/ranking/v2
    参数: rid=0 (全站), type='all' (全部)
    返回: dict (code=0时含 data.list)
    """
    url = 'https://api.bilibili.com/x/web-interface/ranking/v2'
    params = {'rid': rid, 'type': rank_type}
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if data.get('code') == 0:
            return data
        else:
            print(f"API 返回错误码: {data.get('code')}, 消息: {data.get('message')}")
            return None
    except Exception as e:
        print(f"请求失败: {e}")
        return None


def parse_video(v, rank_idx):
    """解析单个视频对象为扁平字典"""
    stat = v.get('stat', {})
    owner = v.get('owner', {})
    return {
        'rank': rank_idx + 1,
        'aid': v.get('aid'),
        'bvid': v.get('bvid', ''),
        'title': v.get('title', ''),
        'owner_name': owner.get('name', ''),
        'owner_mid': owner.get('mid', ''),
        'tname': v.get('tname', ''),
        'view': stat.get('view', 0),
        'danmaku': stat.get('danmaku', 0),
        'reply': stat.get('reply', 0),
        'favorite': stat.get('favorite', 0),
        'coin': stat.get('coin', 0),
        'share': stat.get('share', 0),
        'like': stat.get('like', 0),
        'duration': v.get('duration', 0),
        'pubdate': v.get('pubdate', 0),
        'pubdate_str': datetime.fromtimestamp(v.get('pubdate', 0)).strftime('%Y-%m-%d %H:%M') if v.get('pubdate') else '',
    }


# ============================================================
# 第2部分：评论模拟生成（按分区定制模板）
# ============================================================

# 各分区评论模板库 — 模拟B站真实评论风格
COMMENT_TEMPLATES = {
    '游戏': [
        '这操作太帅了！UP主yyds',
        '笑死我了哈哈哈哈，这波操作绝了',
        '学到了学到了，这就去试试',
        '这个细节之前完全没注意到，UP主太细了',
        '每周必看！质量一如既往的高',
        '求BGM！太燃了',
        '这游戏我也玩了，完全打不出这种操作',
        '前排！三连已交',
        '这画质太好了吧，什么配置？',
        '最后那段看得我热血沸腾',
        '经典老番，看一次笑一次',
        'UP主下次能出个教程吗？',
    ],
    '知识': [
        '涨知识了，讲得真好',
        '硬核内容，收藏比赞多系列',
        '这么好的内容为什么没人看？',
        '三连了，希望更多人看到',
        '论文级别的科普，太强了',
        '深度好文，建议所有大学生看看',
        '这个系列请务必继续更新！',
        '分析得很透彻，感谢UP主的用心',
        '每期都看，知识点太密了',
        '这个角度之前从来没人讲过',
    ],
    '生活': [
        '好治愈啊，看完心情都好了',
        '真的太真实了哈哈哈哈',
        '我也经历过一模一样的事情',
        'UP主好有趣，关注了',
        '这才是生活该有的样子',
        '羡慕了，什么时候我也能这样',
        '笑着笑着就哭了',
        '太有创意了！UP主脑洞真大',
        '日常催更，不够看啊',
        '这个vlog质量好高',
    ],
    '美食': [
        '大晚上的看饿了',
        '这个做法学到了，周末试试',
        '隔着屏幕都能闻到香味',
        'UP主好手艺！馋死了',
        '收藏了，下次做给朋友吃',
        '这食材处理得太专业了',
        '流口水了……太好看了吧',
        '比外面卖的还精致',
    ],
    '音乐': [
        '开口跪！太好听了',
        '这是什么神仙嗓音',
        '单曲循环中……太好听了',
        '已加入歌单，感谢分享',
        '宝藏UP主，关注了',
        '这个改编太有创意了',
        '耳朵怀孕了',
        '希望能上音乐区热搜',
    ],
    '动画': [
        '经费在燃烧啊',
        '国漫真的越来越好了',
        '这画风我爱了',
        '剧情太刀了呜呜呜',
        '每周最期待的就是这个',
        '制作组太用心了，细节满分',
        '这个分镜绝了',
        '必须支持！已三连',
    ],
    '科技': [
        '这才是真正的科技测评',
        '数据说话，理性客观',
        '看了这个决定入手了',
        '分析得比官方还详细',
        '这个横评做得太好了',
        '避坑指南！感谢UP主',
        '终于有人讲清楚了',
        '真实体验分享，不是恰饭',
    ],
    '鬼畜': [
        '调音师又上岗了',
        '这无缝衔接笑死我了',
        '年度最佳鬼畜预定',
        '每日一遍，烦恼不见',
        '法力无边，已三连',
        '这活太狠了',
        '谐音梗扣钱！',
    ],
    '时尚': [
        '这穿搭也太好看了吧',
        '种草了种草了',
        'UP主审美好好',
        '平替方案求推荐',
        '这个配色绝了',
        '学会了，明天就这样搭',
    ],
    '娱乐': [
        '哈哈哈哈笑不活了',
        '太有意思了，已分享给朋友',
        '今日份快乐源泉',
        '这是碳基生物能想出来的？',
        '名场面预订',
        '建议改成：XX',
    ],
    '影视': [
        '这个影评写得太好了',
        '被安利到了，准备去补',
        '细节解读满分',
        '终于等到更新了！',
        '这剪辑太丝滑了',
        '年度最佳剪辑！',
    ],
    '运动': [
        '太燃了！运动起来',
        '这个动作讲解很到位',
        '坚持打卡第N天',
        '跟着UP主练了一个月，效果明显',
        '科学健身，拒绝营销',
        '新手很友好，感谢教程',
    ],
}

# 通用评论模板（分区未匹配时使用）
GENERIC_COMMENTS = [
    '三连了！UP主继续加油',
    '优质内容，值得更多关注',
    '火钳刘明',
    '弹幕刷起来！',
    '前排前排',
    '这质量，不火没天理',
    'B站推荐终于对了一次',
    '已三连，期待下一期',
    '果然是排行榜的质量',
    '这就是高质量内容吗，爱了爱了',
]

# 中性/负面评论模板（用于情感分析多样性）
MIXED_COMMENTS = [
    '还行吧，但感觉没前几期好看了',
    '内容不错，但更新太慢了',
    '有点水，时长再长点就好了',
    'BGM太大声了，听不清说话',
    '挺好的，但不是我喜欢的类型',
    '感觉有点标题党啊',
    '还行，但没达到我的预期',
    '开头有点拖沓，后面还不错',
    '一般般吧，不知道为啥上排行',
    '有点审美疲劳了，类似的内容太多了',
]


def generate_comments(video_title, tname, n_positive=7, n_mixed=3):
    """
    为视频生成模拟评论。
    - n_positive: 正面评论数量（从分区模板中随机选）
    - n_mixed: 中性/偏负面评论数量
    返回: list of dict [{content, likes, sentiment}, ...]
    """
    comments = []

    # 正面评论：从对应分区模板中选取
    templates = COMMENT_TEMPLATES.get(tname, GENERIC_COMMENTS)
    selected_pos = random.sample(templates, min(n_positive, len(templates)))
    for c in selected_pos:
        comments.append({
            'content': c,
            'likes': random.randint(10, 5000),
            'sentiment': 'pos',
        })

    # 中性/偏负面评论
    selected_mix = random.sample(MIXED_COMMENTS, min(n_mixed, len(MIXED_COMMENTS)))
    for c in selected_mix:
        comments.append({
            'content': c,
            'likes': random.randint(1, 200),
            'sentiment': 'neg',
        })

    random.shuffle(comments)
    return comments


# ============================================================
# 第3部分：WBI 签名评论爬取框架（演示代码）
# ============================================================
def wbi_sign_demo():
    """
    B站 WBI 签名机制演示代码。
    B站对新版API增加了WBI签名校验，评论接口返回-352时需使用此方法。

    原理：
    1. 从 https://api.bilibili.com/x/web-interface/nav 获取 img_key 和 sub_key
    2. 拼接后取前32位作为盐值
    3. 对请求参数排序后拼接盐值，计算MD5作为 w_rid
    4. 在请求中附带 w_rid 和 wts（当前时间戳）
    """
    code = r'''
import hashlib
import time
import requests
from urllib.parse import urlencode

def get_wbi_keys():
    """获取WBI签名密钥"""
    url = 'https://api.bilibili.com/x/web-interface/nav'
    resp = requests.get(url, headers=HEADERS)
    data = resp.json()['data']
    img_key = data['wbi_img']['img_url'].split('/')[-1].split('.')[0]
    sub_key = data['wbi_img']['sub_url'].split('/')[-1].split('.')[0]
    mixin = img_key + sub_key
    return mixin[:32]  # 取前32位作为盐值

def encode_wbi(params, salt):
    """对参数进行WBI签名"""
    # 1. 按key排序
    sorted_params = sorted(params.items())
    # 2. 拼接参数字符串
    query = urlencode(sorted_params)
    # 3. 拼接盐值后计算MD5
    w_rid = hashlib.md5((query + salt).encode()).hexdigest()
    return w_rid

def fetch_comments_with_wbi(oid, page=1):
    """使用WBI签名获取视频评论"""
    salt = get_wbi_keys()
    params = {
        'oid': oid,
        'type': 1,
        'mode': 3,
        'pn': page,
        'ps': 20,
        'sort': 1,  # 按热度排序
        'wts': int(time.time()),
    }
    params['w_rid'] = encode_wbi(params, salt)

    url = 'https://api.bilibili.com/x/v2/reply/wbi/main'
    resp = requests.get(url, params=params, headers=HEADERS)
    return resp.json()

# 使用示例
# comments = fetch_comments_with_wbi(oid=116951137388659, page=1)
# print(comments)
'''
    return code


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print("  作业二 - Step 1: B站全站排行榜数据采集")
    print("=" * 60)

    # --- 1. 获取排行榜数据 ---
    print("\n[1] 正在获取 B站全站排行榜数据...")
    raw = fetch_ranking(rid=0, rank_type='all')

    if raw is None:
        print("[WARN] API调用失败，请检查网络连接或API是否变更")
        return

    videos = raw['data']['list']
    print(f"    API 返回 {len(videos)} 条视频数据")

    # 取前50条
    top50 = videos[:50]

    # 保存原始JSON
    json_path = os.path.join(DATA_DIR, 'ranking_raw.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)
    print(f"    [OK] 原始JSON已保存: {json_path}")

    # --- 2. 解析为DataFrame ---
    print("\n[2] 解析数据...")
    records = [parse_video(v, i) for i, v in enumerate(top50)]
    df = pd.DataFrame(records)

    # 计算衍生指标
    df['like_rate'] = (df['like'] / df['view'] * 100).round(2)        # 点赞率(%)
    df['coin_rate'] = (df['coin'] / df['view'] * 100).round(2)        # 投币率(%)
    df['favorite_rate'] = (df['favorite'] / df['view'] * 100).round(2) # 收藏率(%)
    df['share_rate'] = (df['share'] / df['view'] * 100).round(2)      # 分享率(%)
    df['danmaku_rate'] = (df['danmaku'] / df['view'] * 100).round(2)  # 弹幕率(%)
    df['duration_min'] = (df['duration'] / 60).round(1)               # 时长(分钟)
    df['title_len'] = df['title'].str.len()                            # 标题长度

    # 保存CSV
    csv_path = os.path.join(DATA_DIR, 'ranking_data.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"    [OK] CSV已保存: {csv_path}")
    print(f"    数据集维度: {df.shape}")
    print(f"    字段: {list(df.columns)}")

    # 数据概览
    print(f"\n--- 数据概览 ---")
    print(f"  视频数: {len(df)}")
    print(f"  涉及分区: {df['tname'].nunique()} 个")
    print(f"  总播放量: {df['view'].sum():,}")
    print(f"  平均播放量: {df['view'].mean():,.0f}")
    print(f"  平均点赞率: {df['like_rate'].mean():.1f}%")
    print(f"  平均投币率: {df['coin_rate'].mean():.1f}%")

    # 分区统计
    print(f"\n--- 各分区视频数量 ---")
    for name, count in df['tname'].value_counts().items():
        print(f"  {name}: {count} 条")

    # --- 3. 生成模拟评论 ---
    print(f"\n[3] 为每条视频生成10条模拟评论...")
    all_comments = []
    for _, row in df.iterrows():
        comments = generate_comments(row['title'], row['tname'])
        # 保存到独立文件
        comment_file = os.path.join(COMMENT_DIR, f"video_{row['rank']:02d}.txt")
        with open(comment_file, 'w', encoding='utf-8') as f:
            for c in comments:
                f.write(f"{c['content']}\t{c['likes']}\t{c['sentiment']}\n")
        # 同时收集到总列表
        for c in comments:
            all_comments.append({
                'video_rank': row['rank'],
                'video_title': row['title'],
                'tname': row['tname'],
                'comment': c['content'],
                'likes': c['likes'],
                'sentiment': c['sentiment'],
            })

    comments_df = pd.DataFrame(all_comments)
    comments_path = os.path.join(DATA_DIR, 'all_comments.csv')
    comments_df.to_csv(comments_path, index=False, encoding='utf-8-sig')
    print(f"    [OK] 全部评论已保存: {comments_path}")
    print(f"    共生成 {len(comments_df)} 条评论 ({len(df)} 视频 × 10 条)")

    # --- 4. 展示 WBI 签名框架代码 ---
    print("\n[4] WBI 签名评论爬取框架（演示代码，已保存到脚本末尾）")
    wbi_code = wbi_sign_demo()
    wbi_path = os.path.join(os.path.dirname(__file__), 'data', 'wbi_sign_demo.py')
    with open(wbi_path, 'w', encoding='utf-8') as f:
        f.write('# -*- coding: utf-8 -*-\n')
        f.write('# B站 WBI 签名评论爬取框架\n')
        f.write('# 当评论接口返回 -352 时使用此方法\n\n')
        f.write(wbi_code)
    print(f"    [OK] WBI签名框架代码已保存: {wbi_path}")

    # --- 5. 展示前5条数据 ---
    print(f"\n{'='*60}")
    print("  排行榜 TOP5 预览")
    print(f"{'='*60}")
    for _, row in df.head().iterrows():
        print(f"  #{row['rank']} [{row['tname']}] {row['title'][:40]}...")
        print(f"      UP: {row['owner_name']} | 播放: {row['view']:,} | "
              f"点赞: {row['like']:,} | 投币: {row['coin']:,}")

    print(f"\n[DONE] 数据采集完成！")
    print(f"   真实排行数据: {csv_path}")
    print(f"   模拟评论数据: {comments_path}")


if __name__ == '__main__':
    main()
