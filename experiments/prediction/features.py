"""Feature engineering adapted from xcai2/Instacart-Market-Basket-Analysis.
Original license: ../../upstream/LICENSE. Source cells: 32, 35, 37, 39, 41, 42, 44, 47, 48, 49, 50, 51, 53, 55, 57, 59, 61, 64.
"""
import numpy as np
import pandas as pd


def build_features(orders, order_products_prior, order_products_train, products, train_users):
    # ============================================================
    # Step 2: Build prior tables
    # prior_all    = ALL users' prior orders  → used for product / aisle / department features
    # prior_train_users = train users' prior orders only → used for user / user-product features
    # prior_all_prod    = prior_all joined with product metadata (aisle_id, department_id)
    # ============================================================

    prior_all = (
        orders[orders['eval_set'] == 'prior']
        .merge(order_products_prior, on='order_id')
    )

    prior_train_users = prior_all[prior_all['user_id'].isin(train_users)]

    # Join aisle_id and department_id onto prior_all for aisle/department-level features
    prior_all_prod = prior_all.merge(
        products[['product_id', 'aisle_id', 'department_id']], on='product_id', how='left'
    )

    # prior_train_users with product metadata, used for user-aisle and user-department features
    prior_train_users_prod = prior_train_users.merge(
        products[['product_id', 'aisle_id', 'department_id']], on='product_id', how='left'
    )

    # Order-level rows for train users only (one row per order, no product explosion)
    # Used for features that operate on order-level data (e.g. days_since_prior_order)
    prior_orders_train_users = orders[
        (orders['eval_set'] == 'prior') & (orders['user_id'].isin(train_users))
    ]

    # Train set orders for train users (used for order-level features on the prediction order)
    #train_orders_meta = orders[orders['eval_set'] == 'train'][['order_id', 'user_id', 'days_since_prior_order']].copy()

    # p_reorder_rate: overall fraction of times this product was reordered across all purchases
    # p_avg_cart_position: average position at which this product is added to cart
    # p_total_purchases: total number of times this product was purchased
    # p_distinct_users: number of distinct users who have purchased this product
    product_features = prior_all.groupby('product_id').agg(
        p_reorder_rate=('reordered', 'mean'),
        p_avg_cart_position=('add_to_cart_order', 'mean'),
        p_total_purchases=('product_id', 'size'),
        p_distinct_users=('user_id', 'nunique')
    ).reset_index()


    # p_is_organic: binary flag, 1 if the product name contains 'Organic'
    product_features = product_features.merge(
        products[['product_id', 'product_name']], on='product_id', how='left'
    )
    product_features['p_is_organic'] = (
        product_features['product_name'].str.contains('Organic', case=False).fillna(False).astype(int)
    )
    product_features.drop(columns=['product_name'], inplace=True)

    # a_reorder_rate: average reorder rate across all products in this aisle
    # a_total_orders: total number of line-item purchases from this aisle
    # a_std_add_to_cart: std of add-to-cart position for products in this aisle
    # a_unique_users: number of distinct users who purchased from this aisle
    aisle_features = prior_all_prod.groupby('aisle_id').agg(
        a_reorder_rate=('reordered', 'mean'),
        a_total_orders=('reordered', 'count'),
        a_std_add_to_cart=('add_to_cart_order', 'std'),
        a_unique_users=('user_id', 'nunique')
    ).reset_index()

    # d_reorder_rate: average reorder rate across all products in this department
    # d_total_orders: total number of line-item purchases from this department
    # d_mean_add_to_cart: mean add-to-cart position for products in this department
    # d_std_add_to_cart: std of add-to-cart position for products in this department
    # d_unique_users: number of distinct users who purchased from this department
    department_features = prior_all_prod.groupby('department_id').agg(
        d_reorder_rate=('reordered', 'mean'),
        d_total_orders=('reordered', 'count'),
        d_mean_add_to_cart=('add_to_cart_order', 'mean'),
        d_std_add_to_cart=('add_to_cart_order', 'std'),
        d_unique_users=('user_id', 'nunique')
    ).reset_index()

    # user_total_orders: number of distinct prior orders placed by the user
    # user_reorder_rate: fraction of prior line-items that were reorders
    # user_avg_basket_size: average number of products per order
    user_features = prior_train_users.groupby('user_id').agg(
        u_total_orders=('order_id', 'nunique'),
        u_reorder_rate=('reordered', 'mean'),
        u_avg_basket_size=(
            'product_id',
            lambda x: x.count() / prior_train_users.loc[x.index, 'order_id'].nunique()
        )
    ).reset_index()

    # u_total_unique_products: number of distinct products the user has ever purchased
    _u_unique_products = (
        prior_train_users.groupby('user_id')['product_id']
        .nunique()
        .reset_index(name='u_total_unique_products')
    )
    user_features = user_features.merge(_u_unique_products, on='user_id')

    # u_total_reorders: total count of reordered line-items across all prior orders
    _u_total_reorders = (
        prior_train_users.groupby('user_id')['reordered']
        .sum()
        .reset_index(name='u_total_reorders')
    )
    user_features = user_features.merge(_u_total_reorders, on='user_id')

    # u_avg_days_interval: average days between consecutive orders (excl. first order's null)
    _u_avg_days = (
        prior_orders_train_users.groupby('user_id')
        .agg(u_avg_days_interval=('days_since_prior_order', 'mean'))
        .reset_index()
    )
    user_features = user_features.merge(_u_avg_days, on='user_id')

    # u_std_days_interval: std of days-since-prior-order, measures regularity of ordering cadence
    _u_std_days = (
        prior_orders_train_users.groupby('user_id')['days_since_prior_order']
        .std()
        .fillna(0)
        .reset_index(name='u_std_days_interval')
    )
    user_features = user_features.merge(_u_std_days, on='user_id')

    # u_recency_days: days between the user's last prior order and the train order

    _u_recency = (
        orders.loc[orders.eval_set == 'train', ['user_id', 'days_since_prior_order']]
        .rename(columns={'days_since_prior_order': 'u_recency_days'})
    )
    _u_recency['u_recency_days'] = _u_recency['u_recency_days'].fillna(0)
    user_features = user_features.merge(_u_recency, on='user_id', how='left')

    # u_dow_habit: modal day-of-week on which the user places orders
    # u_hour_habit: modal hour-of-day on which the user places orders
    # u_std_dow: std of order day-of-week (measures how spread the user's ordering days are)
    _u_time_habits = (
        prior_orders_train_users.groupby('user_id').agg(
            u_dow_habit=('order_dow', lambda x: x.mode()[0] if not x.mode().empty else x.iloc[0]),
            u_hour_habit=('order_hour_of_day', lambda x: x.mode()[0] if not x.mode().empty else x.iloc[0]),
            u_std_dow=('order_dow', 'std')
        ).reset_index()
    )
    _u_time_habits['u_std_dow'] = _u_time_habits['u_std_dow'].fillna(0)
    user_features = user_features.merge(_u_time_habits, on='user_id')

    # u_std_hour: std of hour-of-day at which the user places orders
    _u_std_hour = (
        prior_orders_train_users.groupby('user_id')['order_hour_of_day']
        .std()
        .fillna(0)
        .reset_index(name='u_std_hour')
    )
    user_features = user_features.merge(_u_std_hour, on='user_id')

    # u_unique_aisles: number of distinct aisles the user has purchased from
    # u_unique_departments: number of distinct departments the user has purchased from
    _u_aisle_dept = prior_train_users_prod.groupby('user_id').agg(
        u_unique_aisles=('aisle_id', 'nunique'),
        u_unique_departments=('department_id', 'nunique')
    ).reset_index()
    user_features = user_features.merge(_u_aisle_dept, on='user_id')

    # u_top_department_share: share of purchases attributed to the user's most-purchased department
    # (measures how concentrated/specialized a user's shopping is)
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

    # u_reorder_in_order: average per-order reorder ratio (first compute reorder ratio within each order,
    # then average across orders per user — differs from user_reorder_rate which is a flat mean over all line-items)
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

    # u_reorder_1 / u_reorder_2 / u_reorder_3: reorder ratio of the user's most recent / 2nd most recent
    # / 3rd most recent prior order (rank 1 = most recent). Captures short-term reorder behaviour.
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

    # u_order_interval_trend: ratio of the most recent order interval to the mean of the last 3 intervals.
    # >1 means the user is ordering less frequently recently; <1 means more frequently recently.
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

    # ua_purchase_share: fraction of this user's total purchases that came from this aisle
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

    # ud_purchase_share: fraction of this user's total purchases that came from this department
    ud_features = (
        prior_train_users_prod.groupby(['user_id', 'department_id'])
        .agg(user_dept_cnt=('product_id', 'count'))
        .reset_index()
        .merge(_user_total, on='user_id')
    )
    ud_features['ud_purchase_share'] = ud_features['user_dept_cnt'] / ud_features['user_total_cnt']
    ud_features = ud_features[['user_id', 'department_id', 'ud_purchase_share']]

    # up_purchase_count: number of times this user has purchased this product in prior orders
    # up_reorder_rate: fraction of this user's purchases of this product that were reorders
    # up_avg_add_to_cart: average add-to-cart position for this product by this user
    up_features = prior_train_users.groupby(['user_id', 'product_id']).agg(
        up_purchase_count=('order_id', 'count'),
        up_reorder_rate=('reordered', 'mean'),
        up_avg_add_to_cart=('add_to_cart_order', 'mean'),
    ).reset_index()

    # up_last_order_number: order_number of the most recent prior order in which user bought this product
    # up_first_order_number: order_number of the first prior order in which user bought this product
    # up_first_to_last_span: order_number span between first and last purchase (0 = bought only once)
    _up_order_stats = prior_train_users.groupby(['user_id', 'product_id']).agg(
        up_last_order_number=('order_number', 'max'),
        up_first_order_number=('order_number', 'min')
    ).reset_index()
    _up_order_stats['up_first_to_last_span'] = (
        _up_order_stats['up_last_order_number'] - _up_order_stats['up_first_order_number']
    )
    up_features = up_features.merge(_up_order_stats, on=['user_id', 'product_id'])

    # up_orders_since_last_purchase: how many orders ago (in order_number units) the user last bought this product
    _user_max_order = (
        prior_train_users.groupby('user_id')['order_number']
        .max().reset_index().rename(columns={'order_number': 'user_max_order_number'})
    )
    up_features = up_features.merge(_user_max_order, on='user_id')
    up_features['up_orders_since_last_purchase'] = (
        up_features['user_max_order_number'] - up_features['up_last_order_number']
    )
    up_features.drop(columns=['user_max_order_number'], inplace=True)

    # up_avg_repeat_gap_orders: mean gap (in order_number units) between consecutive purchases of
    # this product by this user. NaN (only bought once) is filled with 0.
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

    # Build cumulative days timeline per user (sum of days_since_prior_order up to each order)
    # This is needed to convert order-number-based recency into calendar-day-based recency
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

    # up_avg_days_since: mean of days_since_prior_order across all orders in which user purchased this product
    # NaN means the user only bought this product in their very first order (no days_since_prior_order).
    # Fill with the user's own u_avg_days_interval as a best estimate.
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

    # up_last_days_since: number of calendar days elapsed since the user last purchased this product,
    # measured from the date of the train order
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

    # up_order_frequency: purchase count divided by user's total order count
    # (probability of seeing this product in any given order)
    up_features = up_features.merge(
        user_features[['user_id', 'u_total_orders']], on='user_id', how='left'
    )
    up_features['up_order_frequency'] = up_features['up_purchase_count'] / up_features['u_total_orders']
    up_features.drop(columns=['u_total_orders'], inplace=True)


    # up_last_1 / up_last_2 / up_last_3: binary flag indicating whether user purchased this product
    # in their most recent (up_last_1), 2nd most recent (up_last_2), or 3rd most recent (up_last_3) prior order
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

    # up_purchase_trend: ratio of recent purchase frequency to overall purchase frequency.
    # 'Recent' = last three orders in the user's order_number range.
    # >1 means the user is buying this product more frequently recently.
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

    # o_gap_bin: binned version of days_since_prior_order into 6 buckets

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

    # Candidates: all (user, product) pairs seen in train users' prior orders
    candidates = prior_train_users[['user_id', 'product_id']].drop_duplicates()

    # Join product metadata to get aisle_id and department_id for aisle/dept feature joins
    candidates = candidates.merge(
        products[['product_id', 'aisle_id', 'department_id']], on='product_id', how='left'
    )

    # --- User-level features ---
    candidates = candidates.merge(user_features, on='user_id', how='left')

    # --- Product-level features ---
    candidates = candidates.merge(product_features, on='product_id', how='left')

    # --- Aisle-level features ---
    candidates = candidates.merge(aisle_features, on='aisle_id', how='left')

    # --- Department-level features ---
    candidates = candidates.merge(department_features, on='department_id', how='left')

    # --- User x Aisle features ---
    candidates = candidates.merge(ua_features, on=['user_id', 'aisle_id'], how='left')

    # --- User x Department features ---
    candidates = candidates.merge(ud_features, on=['user_id', 'department_id'], how='left')

    # --- User x Product features ---
    candidates = candidates.merge(up_features, on=['user_id', 'product_id'], how='left')

    # --- Order-level features ---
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

    # ALL rate/ratio features between [0, 1]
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
