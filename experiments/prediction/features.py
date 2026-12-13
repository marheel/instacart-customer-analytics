"""特征工程改编自 xcai2/Instacart-Market-Basket-Analysis。
原始许可见 ../../upstream/LICENSE。对应 Notebook 单元为 32、35、37、39、41、42、44、47、48、49、50、51、53、55、57、59、61、64。
"""
import numpy as np
import pandas as pd


def build_features(orders, order_products_prior, order_products_train, products, train_users):
    # ============================================================
    # 构建历史订单表，用于计算末单之前的购买特征。
    # prior_all 包含抽样用户的全部历史明细，用于计算商品、品类和部门特征。
    # prior_train_users 只保留有末单标签的用户，用于计算用户及用户–商品特征。
    # prior_all_prod 在历史明细中补充商品的品类和部门编号。
    # ============================================================

    prior_all = (
        orders[orders['eval_set'] == 'prior']
        .merge(order_products_prior, on='order_id')
    )

    prior_train_users = prior_all[prior_all['user_id'].isin(train_users)]

    # 为每条历史商品记录关联品类和部门编号。
    prior_all_prod = prior_all.merge(
        products[['product_id', 'aisle_id', 'department_id']], on='product_id', how='left'
    )

    # 为有标签用户的历史明细关联商品属性，用于统计其品类和部门偏好。
    prior_train_users_prod = prior_train_users.merge(
        products[['product_id', 'aisle_id', 'department_id']], on='product_id', how='left'
    )

    # 为有标签用户保留订单级记录，每笔订单只出现一次。
    # 下单间隔等指标按订单汇总，避免大购物篮获得更高权重。
    prior_orders_train_users = orders[
        (orders['eval_set'] == 'prior') & (orders['user_id'].isin(train_users))
    ]


    # 商品复购率以该商品的全部历史购买明细为分母。
    # 平均加购位置取该商品在购物篮中加入次序的均值。
    # 每条历史商品明细计为一次购买。
    # 购买人数按用户去重。
    product_features = prior_all.groupby('product_id').agg(
        p_reorder_rate=('reordered', 'mean'),
        p_avg_cart_position=('add_to_cart_order', 'mean'),
        p_total_purchases=('product_id', 'size'),
        p_distinct_users=('user_id', 'nunique')
    ).reset_index()


    # 根据商品名是否含 Organic 生成有机商品标记。
    product_features = product_features.merge(
        products[['product_id', 'product_name']], on='product_id', how='left'
    )
    product_features['p_is_organic'] = (
        product_features['product_name'].str.contains('Organic', case=False).fillna(False).astype(int)
    )
    product_features.drop(columns=['product_name'], inplace=True)

    # 按品类汇总复购明细占比。
    # 购买量按商品明细行数统计。
    # 加购位置的标准差反映该品类加入购物篮的次序波动。
    # 购买人数在品类内按用户去重。
    aisle_features = prior_all_prod.groupby('aisle_id').agg(
        a_reorder_rate=('reordered', 'mean'),
        a_total_orders=('reordered', 'count'),
        a_std_add_to_cart=('add_to_cart_order', 'std'),
        a_unique_users=('user_id', 'nunique')
    ).reset_index()

    # 按部门汇总复购明细占比。
    # 部门购买量按商品明细行数统计。
    # 计算部门内商品的平均加购位置。
    # 计算部门内商品加购位置的标准差。
    # 购买人数在部门内按用户去重。
    department_features = prior_all_prod.groupby('department_id').agg(
        d_reorder_rate=('reordered', 'mean'),
        d_total_orders=('reordered', 'count'),
        d_mean_add_to_cart=('add_to_cart_order', 'mean'),
        d_std_add_to_cart=('add_to_cart_order', 'std'),
        d_unique_users=('user_id', 'nunique')
    ).reset_index()

    # 按订单号去重，得到每位用户的历史下单次数。
    # 用户复购率等于历史复购明细行数除以历史商品总行数。
    # 平均篮子大小等于历史商品总行数除以历史订单数。
    user_features = prior_train_users.groupby('user_id').agg(
        u_total_orders=('order_id', 'nunique'),
        u_reorder_rate=('reordered', 'mean'),
        u_avg_basket_size=(
            'product_id',
            lambda x: x.count() / prior_train_users.loc[x.index, 'order_id'].nunique()
        )
    ).reset_index()

    # 统计每位用户买过的不同商品数。
    _u_unique_products = (
        prior_train_users.groupby('user_id')['product_id']
        .nunique()
        .reset_index(name='u_total_unique_products')
    )
    user_features = user_features.merge(_u_unique_products, on='user_id')

    # 统计用户历史订单中标为复购的商品行数。
    _u_total_reorders = (
        prior_train_users.groupby('user_id')['reordered']
        .sum()
        .reset_index(name='u_total_reorders')
    )
    user_features = user_features.merge(_u_total_reorders, on='user_id')

    # 计算用户平均下单间隔，忽略首单缺失的间隔。
    _u_avg_days = (
        prior_orders_train_users.groupby('user_id')
        .agg(u_avg_days_interval=('days_since_prior_order', 'mean'))
        .reset_index()
    )
    user_features = user_features.merge(_u_avg_days, on='user_id')

    # 用下单间隔的标准差衡量购买周期的波动。
    _u_std_days = (
        prior_orders_train_users.groupby('user_id')['days_since_prior_order']
        .std()
        .fillna(0)
        .reset_index(name='u_std_days_interval')
    )
    user_features = user_features.merge(_u_std_days, on='user_id')

    # 目标订单与上一笔历史订单之间的间隔天数。

    _u_recency = (
        orders.loc[orders.eval_set == 'train', ['user_id', 'days_since_prior_order']]
        .rename(columns={'days_since_prior_order': 'u_recency_days'})
    )
    _u_recency['u_recency_days'] = _u_recency['u_recency_days'].fillna(0)
    user_features = user_features.merge(_u_recency, on='user_id', how='left')

    # 用户最常下单的星期取众数。
    # 用户最常下单的小时取众数。
    # 用星期编号的标准差描述下单日期的分散程度。
    _u_time_habits = (
        prior_orders_train_users.groupby('user_id').agg(
            u_dow_habit=('order_dow', lambda x: x.mode()[0] if not x.mode().empty else x.iloc[0]),
            u_hour_habit=('order_hour_of_day', lambda x: x.mode()[0] if not x.mode().empty else x.iloc[0]),
            u_std_dow=('order_dow', 'std')
        ).reset_index()
    )
    _u_time_habits['u_std_dow'] = _u_time_habits['u_std_dow'].fillna(0)
    user_features = user_features.merge(_u_time_habits, on='user_id')

    # 统计用户下单小时的标准差。
    _u_std_hour = (
        prior_orders_train_users.groupby('user_id')['order_hour_of_day']
        .std()
        .fillna(0)
        .reset_index(name='u_std_hour')
    )
    user_features = user_features.merge(_u_std_hour, on='user_id')

    # 统计用户买过的不同品类数。
    # 统计用户买过的不同部门数。
    _u_aisle_dept = prior_train_users_prod.groupby('user_id').agg(
        u_unique_aisles=('aisle_id', 'nunique'),
        u_unique_departments=('department_id', 'nunique')
    ).reset_index()
    user_features = user_features.merge(_u_aisle_dept, on='user_id')

    # 用购买最多的部门占用户全部商品明细的比例衡量购买集中度。
    _u_dept_cnt = (
        prior_train_users_prod.groupby(['user_id', 'department_id'])
        .size().rename('dept_cnt').reset_index()
    )
    _u_total_cnt = (
        prior_train_users_prod.groupby('user_id')
        .size().rename('user_total_cnt').reset_index()
    )
    _u_dept_share = _u_dept_cnt.merge(_u_total_cnt, on='user_id')
    _u_dept_share['dept_share'] = _u_dept_share['dept_cnt'] / _u_dept_share['user_total_cnt']
    _u_top_dept = (
        _u_dept_share.groupby('user_id', as_index=False)['dept_share']
        .max()
        .rename(columns={'dept_share': 'u_top_department_share'})
    )
    user_features = user_features.merge(_u_top_dept, on='user_id')

    # 先求每单复购商品占比，再按用户平均，每笔订单权重相同。
    _order_rr = (
        prior_train_users
        .groupby(['user_id', 'order_number'])['reordered']
        .mean()
        .reset_index(name='order_reorder_ratio')
    )
    _u_reorder_in_order = (
        _order_rr.groupby('user_id')['order_reorder_ratio']
        .mean()
        .reset_index(name='u_reorder_in_order')
    )
    user_features = user_features.merge(_u_reorder_in_order, on='user_id')

    # 分别保留最近三笔历史订单的商品件数和单内复购占比。
    # 订单从近到远编号，1 代表最近一笔。
    _order_sizes = (
        prior_train_users
        .groupby(['user_id', 'order_number'])['product_id']
        .count()
        .reset_index(name='item_count')
    )
    _order_sizes['rank'] = (
        _order_sizes.groupby('user_id')['order_number']
        .rank(method='first', ascending=False).astype(int)
    )
    _last3_sizes = _order_sizes[_order_sizes['rank'] <= 3][['user_id', 'rank', 'item_count']]
    u_orders_last3 = (
        _last3_sizes
        .pivot_table(index='user_id', columns='rank', values='item_count')
        .reset_index()
    )
    u_orders_last3 = u_orders_last3.reindex(columns=['user_id', 1, 2, 3]).fillna(np.nan)
    u_orders_last3.columns = ['user_id', 'u_orders_1', 'u_orders_2', 'u_orders_3']
    user_features = user_features.merge(u_orders_last3, on='user_id', how='left')

    _rr_per_order = (
        prior_train_users
        .groupby(['user_id', 'order_number'])['reordered']
        .mean()
        .reset_index(name='reorder_ratio')
    )
    _user_max_prior = (
        prior_train_users.groupby('user_id')['order_number']
        .max().reset_index().rename(columns={'order_number': 'max_prior_order_number'})
    )
    _rr_per_order = _rr_per_order.merge(_user_max_prior, on='user_id')
    _rr_per_order['recent_k'] = _rr_per_order['max_prior_order_number'] - _rr_per_order['order_number'] + 1
    _rr_last3 = (
        _rr_per_order[_rr_per_order['recent_k'].isin([1, 2, 3])]
        .pivot(index='user_id', columns='recent_k', values='reorder_ratio')
        .reindex(columns=[1, 2, 3])
        .rename(columns={1: 'u_reorder_1', 2: 'u_reorder_2', 3: 'u_reorder_3'})
        .reset_index()
    )
    user_features = user_features.merge(_rr_last3, on='user_id', how='left')

    # 用最近一次历史下单间隔除以最近三次间隔的均值。
    # 比值大于 1 表示最近一次等待更久，小于 1 表示最近一次间隔更短。
    _user_orders_dedup = (
        prior_train_users[['user_id', 'order_number', 'days_since_prior_order']]
        .drop_duplicates()
        .sort_values(['user_id', 'order_number'])
    )
    _user_orders_dedup['rank'] = (
        _user_orders_dedup.groupby('user_id')['order_number']
        .rank(method='first', ascending=False).astype(int)
    )
    _last_interval = (
        _user_orders_dedup[_user_orders_dedup['rank'] == 1]
        [['user_id', 'days_since_prior_order']]
        .rename(columns={'days_since_prior_order': 'last_interval'})
    )
    _mean_last3 = (
        _user_orders_dedup[_user_orders_dedup['rank'] <= 3]
        .groupby('user_id')['days_since_prior_order']
        .mean().reset_index(name='mean_last3_interval')
    )
    _interval_trend = _last_interval.merge(_mean_last3, on='user_id')
    _interval_trend['u_order_interval_trend'] = (
        _interval_trend['last_interval'] / _interval_trend['mean_last3_interval'].replace(0, np.nan).fillna(1)
    )
    user_features = user_features.merge(
        _interval_trend[['user_id', 'u_order_interval_trend']], on='user_id', how='left'
    )

    # 每个品类在该用户历史购买明细中所占的比例。
    _user_total = (
        prior_train_users_prod.groupby('user_id')['product_id']
        .count().reset_index(name='user_total_cnt')
    )
    ua_features = (
        prior_train_users_prod.groupby(['user_id', 'aisle_id'])
        .agg(user_aisle_cnt=('product_id', 'count'))
        .reset_index()
        .merge(_user_total, on='user_id')
    )
    ua_features['ua_purchase_share'] = ua_features['user_aisle_cnt'] / ua_features['user_total_cnt']
    ua_features = ua_features[['user_id', 'aisle_id', 'ua_purchase_share']]

    # 每个部门在该用户历史购买明细中所占的比例。
    ud_features = (
        prior_train_users_prod.groupby(['user_id', 'department_id'])
        .agg(user_dept_cnt=('product_id', 'count'))
        .reset_index()
        .merge(_user_total, on='user_id')
    )
    ud_features['ud_purchase_share'] = ud_features['user_dept_cnt'] / ud_features['user_total_cnt']
    ud_features = ud_features[['user_id', 'department_id', 'ud_purchase_share']]

    # 用户在历史订单中购买该商品的次数。
    # 用户购买该商品的明细中，标为复购的比例。
    # 该商品在用户历史购物篮中的平均加购位置。
    up_features = prior_train_users.groupby(['user_id', 'product_id']).agg(
        up_purchase_count=('order_id', 'count'),
        up_reorder_rate=('reordered', 'mean'),
        up_avg_add_to_cart=('add_to_cart_order', 'mean'),
    ).reset_index()

    # 用户最近一次购买该商品时的订单序号。
    # 用户首次购买该商品时的订单序号。
    # 两个订单序号之差表示购买跨度，仅购买一次时为零。
    _up_order_stats = prior_train_users.groupby(['user_id', 'product_id']).agg(
        up_last_order_number=('order_number', 'max'),
        up_first_order_number=('order_number', 'min')
    ).reset_index()
    _up_order_stats['up_first_to_last_span'] = (
        _up_order_stats['up_last_order_number'] - _up_order_stats['up_first_order_number']
    )
    up_features = up_features.merge(_up_order_stats, on=['user_id', 'product_id'])

    # 用历史末单序号减去最近购买该商品的订单序号。
    _user_max_order = (
        prior_train_users.groupby('user_id')['order_number']
        .max().reset_index().rename(columns={'order_number': 'user_max_order_number'})
    )
    up_features = up_features.merge(_user_max_order, on='user_id')
    up_features['up_orders_since_last_purchase'] = (
        up_features['user_max_order_number'] - up_features['up_last_order_number']
    )
    up_features.drop(columns=['user_max_order_number'], inplace=True)

    # 对同一用户相邻两次购买该商品的订单序号差取平均。
    # 仅购买一次时，缺少可计算的间隔，填为零。
    _up_sorted = prior_train_users.sort_values(['user_id', 'product_id', 'order_number']).copy()
    _up_sorted['_gap'] = (
        _up_sorted.groupby(['user_id', 'product_id'])['order_number'].diff()
    )
    _up_gap = (
        _up_sorted.groupby(['user_id', 'product_id'])['_gap']
        .mean()
        .fillna(0)
        .reset_index(name='up_avg_repeat_gap_orders')
    )
    up_features = up_features.merge(_up_gap, on=['user_id', 'product_id'], how='left')

    # 逐用户累加下单间隔，在订单序列上建立以天为单位的时间轴。
    _orders_train_users_all = orders[orders['user_id'].isin(train_users)].copy()
    _orders_train_users_all = _orders_train_users_all.sort_values(['user_id', 'order_number'])
    _orders_train_users_all['days_filled'] = _orders_train_users_all['days_since_prior_order'].fillna(0)
    _orders_train_users_all['cum_days'] = (
        _orders_train_users_all.groupby('user_id')['days_filled'].cumsum()
    )
    _train_order_meta = (
        _orders_train_users_all[_orders_train_users_all['eval_set'] == 'train']
        [['user_id', 'order_number', 'cum_days']]
        .rename(columns={'order_number': 'train_order_number', 'cum_days': 'train_cum_days'})
    )

    # 取包含该商品的各笔订单与其上一单之间的平均间隔天数。
    # 若该商品只出现在用户首单，间隔均值缺失。
    # 用该用户全部历史订单的平均下单间隔填补缺失。
    _up_avg_days = (
        prior_train_users.groupby(['user_id', 'product_id'])
        .agg(up_avg_days_since=('days_since_prior_order', 'mean'))
        .reset_index()
    )
    up_features = up_features.merge(_up_avg_days, on=['user_id', 'product_id'], how='left')
    up_features = up_features.merge(
        user_features[['user_id', 'u_avg_days_interval']], on='user_id', how='left'
    )
    up_features['up_avg_days_since'] = up_features['up_avg_days_since'].fillna(
        up_features['u_avg_days_interval']
    )
    up_features.drop(columns=['u_avg_days_interval'], inplace=True)

    # 在累计时间轴上计算从上次购买该商品到目标订单的天数。
    _cum_days_per_order = (
        _orders_train_users_all[_orders_train_users_all['eval_set'] == 'prior']
        [['user_id', 'order_number', 'cum_days']]
        .rename(columns={'order_number': 'up_last_order_number', 'cum_days': 'last_cum_days'})
    )
    _up_last_days = (
        up_features[['user_id', 'product_id', 'up_last_order_number']]
        .merge(_cum_days_per_order, on=['user_id', 'up_last_order_number'])
        .merge(_train_order_meta[['user_id', 'train_cum_days']], on='user_id')
    )
    _up_last_days['up_last_days_since'] = _up_last_days['train_cum_days'] - _up_last_days['last_cum_days']
    up_features = up_features.merge(
        _up_last_days[['user_id', 'product_id', 'up_last_days_since']], on=['user_id', 'product_id'], how='left'
    )

    # 历史购买频率等于包含该商品的订单数除以用户历史订单数。
    up_features = up_features.merge(
        user_features[['user_id', 'u_total_orders']], on='user_id', how='left'
    )
    up_features['up_order_frequency'] = up_features['up_purchase_count'] / up_features['u_total_orders']
    up_features.drop(columns=['u_total_orders'], inplace=True)


    # 分别标记用户最近一单、两单前和三单前是否购买过该商品。
    prior_train_users = prior_train_users.copy()
    prior_train_users['order_rank_back'] = (
        prior_train_users.groupby('user_id')['order_number']
        .transform(lambda x: x.max() - x + 1)
    )
    _last_3 = prior_train_users[prior_train_users['order_rank_back'] <= 3].copy()
    _last_3['val'] = 1
    _last_3_pivot = (
        _last_3.pivot_table(
            index=['user_id', 'product_id'], columns='order_rank_back', values='val', fill_value=0
        ).reset_index()
    )
    _last_3_pivot = _last_3_pivot.reindex(columns=['user_id', 'product_id', 1, 2, 3]).fillna(0)
    _last_3_pivot.columns = ['user_id', 'product_id', 'up_last_1', 'up_last_2', 'up_last_3']
    up_features = up_features.merge(
        _last_3_pivot, on=['user_id', 'product_id'], how='left'
    ).fillna({'up_last_1': 0, 'up_last_2': 0, 'up_last_3': 0})

    # 用最近三单购买该商品的频率除以全历史购买频率。
    # 最近三单按每位用户自己的订单序号确定。
    # 比值大于 1 表示该商品近期出现得更频繁。
    _up_total = (
        prior_train_users.groupby(['user_id', 'product_id'])
        .agg(up_total_cnt=('order_id', 'count')).reset_index()
    )
    _u_total_orders = (
        prior_train_users.groupby('user_id')['order_number']
        .nunique().reset_index(name='u_total_orders')
    )
    _u_max_order = (
        prior_train_users.groupby('user_id')['order_number']
        .max().reset_index(name='max_order')
    )
    _u_max_order['recent_cutoff'] = _u_max_order['max_order'] - 3
    _prior_with_cutoff = prior_train_users.merge(_u_max_order[['user_id', 'recent_cutoff']], on='user_id')
    _recent = _prior_with_cutoff[_prior_with_cutoff['order_number'] > _prior_with_cutoff['recent_cutoff']]
    _up_recent = (
        _recent.groupby(['user_id', 'product_id'])
        .agg(up_recent_cnt=('order_id', 'count')).reset_index()
    )
    _recent_orders = _recent.groupby('user_id')['order_number'].nunique().reset_index(name='recent_orders')
    _trend = (
        _up_total
        .merge(_u_total_orders, on='user_id')
        .merge(_up_recent, on=['user_id', 'product_id'], how='left')
        .merge(_recent_orders, on='user_id', how='left')
    )
    _trend['up_recent_cnt'] = _trend['up_recent_cnt'].fillna(0)
    _trend['recent_orders'] = _trend['recent_orders'].fillna(1)
    _trend['overall_freq'] = _trend['up_total_cnt'] / _trend['u_total_orders']
    _trend['recent_freq'] = _trend['up_recent_cnt'] / _trend['recent_orders']
    _trend['up_purchase_trend'] = _trend['recent_freq'] / _trend['overall_freq'].replace(0, np.nan)
    up_features = up_features.merge(
        _trend[['user_id', 'product_id', 'up_purchase_trend']], on=['user_id', 'product_id'], how='left'
    )

    # 将下单间隔天数分为六档；缺失值单列为 unknown。

    train_order_gap = orders[orders['eval_set'] == 'train'][['user_id', 'days_since_prior_order']].copy()

    train_order_gap['o_gap_bin'] = pd.cut(
        train_order_gap['days_since_prior_order'],
        bins=[-0.1, 0.5, 3.5, 7.5, 14.5, 29.5, 30.5],
        labels=['0', '1-3', '4-7', '8-14', '15-29', '30+'],
        include_lowest=True
    )
    train_order_gap['o_gap_bin'] = (
        train_order_gap['o_gap_bin']
        .cat.add_categories('unknown')
        .fillna('unknown')
    )

    order_features = train_order_gap[['user_id', 'o_gap_bin']]

    # 候选是有标签用户在历史订单中买过的所有不同商品。
    candidates = prior_train_users[['user_id', 'product_id']].drop_duplicates()

    # 根据商品编号补齐品类与部门编号，以便关联汇总特征。
    candidates = candidates.merge(
        products[['product_id', 'aisle_id', 'department_id']], on='product_id', how='left'
    )

    # 关联用户特征。
    candidates = candidates.merge(user_features, on='user_id', how='left')

    # 关联商品特征。
    candidates = candidates.merge(product_features, on='product_id', how='left')

    # 关联品类特征。
    candidates = candidates.merge(aisle_features, on='aisle_id', how='left')

    # 关联部门特征。
    candidates = candidates.merge(department_features, on='department_id', how='left')

    # 关联用户在各品类的购买特征。
    candidates = candidates.merge(ua_features, on=['user_id', 'aisle_id'], how='left')

    # 关联用户在各部门的购买特征。
    candidates = candidates.merge(ud_features, on=['user_id', 'department_id'], how='left')

    # 关联用户与具体商品的历史交互特征。
    candidates = candidates.merge(up_features, on=['user_id', 'product_id'], how='left')

    # 关联目标订单的上下文特征。
    candidates = candidates.merge(order_features, on='user_id', how='left')

    train_order_ids = orders[orders['eval_set'] == 'train'][['order_id', 'user_id']]
    train_labels = (
        train_order_ids
        .merge(order_products_train, on='order_id')
        [['user_id', 'product_id']]
    )
    train_labels['label'] = 1

    candidates = candidates.merge(train_labels, on=['user_id', 'product_id'], how='left')
    candidates['label'] = candidates['label'].fillna(0).astype(int)

    assert candidates.duplicated(['user_id', 'product_id']).sum() == 0, 'duplicate (user_id, product_id) pairs found'

    # 检查名称含 rate、ratio 或 share 的比例特征是否都在闭区间 [0, 1] 内。
    rate_cols = [c for c in candidates.columns if 'rate' in c or 'ratio' in c or 'share' in c]
    for col in rate_cols:
        assert candidates[col].dropna().between(0, 1).all(), f'{col} out of [0, 1]'
    print('all rate/ratio/share features in [0, 1]')

    drop_cols = ['user_id', 'product_id', 'aisle_id', 'department_id', 'label']
    feature_cols = [c for c in candidates.columns if c not in drop_cols]

    ordinal_cols = ['o_gap_bin']
    ordinal_categories = [['unknown', '0', '1-3', '4-7', '8-14', '15-29', '30+']]
    numeric_cols = [c for c in feature_cols if c not in ordinal_cols]
    return candidates, numeric_cols, ordinal_categories
