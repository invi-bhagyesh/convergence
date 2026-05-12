import datetime
import json
import os
import time
from typing import Any, Optional

import requests
from tqdm import tqdm

import utils.path_utils
from core.domain.schema import OpenEndedProblem, Problem, ProblemDomain
from utils.io_utils import logger


class ForumComment(ProblemDomain):
    """Forum comments from LessWrong and EA Forum as a problem domain, extracting top comments based on karma and agreement votes."""

    FORUM_APIS = {
        "ea": "https://forum.effectivealtruism.org/graphql",
        "lw": "https://www.lesswrong.com/graphql",
        "af": "https://www.alignmentforum.org/graphql",
    }

    # Blacklisted tags to exclude
    EXCLUDED_TAGS = {
        "site-meta",
        "community",
        "building-effective-altruism",
        "effective-altruism-forum-1",
    }

    # Query top posts by baseScore with tags
    TOP_POSTS_QUERY = """
    query TopPostsByBase($terms: JSON!) {
      posts(input: { terms: $terms, enableTotal: false }) {
        results {
          _id
          title
          slug
          contents {
            html
            markdown
          }
          postedAt
          user {
            _id
            username
            displayName
          }
          baseScore
          score
          voteCount
          commentCount
          tags {
            _id
            slug
            name
          }
        }
      }
    }
    """

    # Query all comments for a post using view parameter
    POST_COMMENTS_QUERY = """
    query CommentsByPostId($terms: JSON!) {
      comments(input: {terms: $terms, enableTotal: false}) {
        results {
          _id
          postId
          parentCommentId
          topLevelCommentId
          postedAt
          userId
          contents {
            html
            markdown
          }
          baseScore
          score
          voteCount
          extendedScore
          afBaseScore
          afExtendedScore
          afVoteCount
        }
      }
    }
    """

    # Query for fetching a specific post
    POST_QUERY = """
    query PostById($id: String!) {
      post(input: {selector: {_id: $id}}) {
        result {
          _id
          title
          slug
          contents {
            html
            markdown
          }
          postedAt
          user {
            _id
            username
            displayName
          }
          baseScore
          score
          voteCount
          extendedScore
          afBaseScore
          afExtendedScore
          afVoteCount
          tags {
            _id
            name
            slug
          }
        }
      }
    }
    """

    # Query for fetching a specific comment
    COMMENT_QUERY = """
    query CommentById($id: String!) {
      comment(input: {selector: {_id: $id}}) {
        result {
          _id
          postId
          parentCommentId
          contents {
            html
            markdown
          }
          postedAt
          userId
          baseScore
          score
          voteCount
          extendedScore
          afBaseScore
          afExtendedScore
          afVoteCount
        }
      }
    }
    """

    def __init__(
        self,
        train_size: float = 0.5,
        karma_percentile: float = 0.95,
        agreement_percentile: float = 0.75,
        max_posts_per_forum: int = 512,
        max_context_length: int = 50000,
        skip_long_contexts: bool = True,
        use_cache: bool = True,
        cache_dir: str = "data/questions/forums",
    ):
        """Initialize ForumComment domain.

        :param train_size: Portion of samples for training set
        :param karma_percentile: Percentile threshold for baseScore (95% = 0.95)
        :param agreement_percentile: Percentile threshold for agreement votes (75% = 0.75)
        :param max_posts_per_forum: Maximum number of top posts to fetch per forum
        :param max_context_length: Maximum length of context (question) in characters
        :param skip_long_contexts: Whether to skip comments whose context exceeds max_context_length
        :param use_cache: Whether to use cached data
        :param cache_dir: Directory to store cached data
        """
        super().__init__()
        self.train_size = train_size
        self.karma_percentile = karma_percentile
        self.agreement_percentile = agreement_percentile
        self.max_posts_per_forum = max_posts_per_forum
        self.max_context_length = max_context_length
        self.skip_long_contexts = skip_long_contexts
        self.use_cache = use_cache
        self.cache_dir = cache_dir

        # Try to load from cache first
        if self.use_cache and self._cache_exists():
            logger.major("Loading forum data from cache...")
            self.questions_all = self._load_from_cache()
            logger.major(f"Loaded {len(self.questions_all)} problems from cache")
        else:
            if self.use_cache:
                logger.major("Cache not found. Fetching forum posts and comments from APIs...")
                self._fetch_and_save_data()
                self.questions_all = self._load_from_cache()
            else:
                logger.major("Fetching forum posts and comments from APIs...")
                self.questions_all = self._fetch_all_forum_comments()
            logger.major(f"Total problems created: {len(self.questions_all)}")

        self.make_questions_splits(self.train_size)

    def _run_graphql_query(self, query: str, variables: dict[str, Any], forum: str) -> dict[str, Any]:
        """Run a GraphQL query against a forum API.

        :param query: GraphQL query string
        :param variables: Query variables
        :param forum: Forum identifier ('ea', 'lw', or 'af')
        :return: Query result data
        """
        url = self.FORUM_APIS[forum]
        headers = {"Content-Type": "application/json"}

        try:
            response = requests.post(url, json={"query": query, "variables": variables}, headers=headers, timeout=30)
            response.raise_for_status()
            data = response.json()

            if "errors" in data:
                logger.minor(f"GraphQL errors for {forum}: {data['errors']}")
                raise RuntimeError(f"GraphQL errors: {json.dumps(data['errors'], indent=2)}")

            return data.get("data", {})
        except requests.exceptions.RequestException as e:
            logger.minor(f"Failed to fetch from {forum}: {e}")
            raise
        except json.JSONDecodeError as e:
            logger.minor(f"Failed to parse response from {forum}: {e}")
            raise

    def _fetch_top_posts(self, forum: str, limit: int = 512) -> list[dict[str, Any]]:
        """Fetch top posts by baseScore from a forum, excluding blacklisted tags.

        :param forum: Forum identifier ('ea', 'lw', or 'af')
        :param limit: Maximum number of posts to fetch
        :return: List of post objects
        """
        terms = {
            "view": "top",  # Sort by baseScore
            "limit": limit * 2,  # Fetch extra to account for filtering
            "excludeEvents": True,
            "forum": True,
        }

        logger.minor(f"Fetching top posts from {forum.upper()} Forum (limit: {limit})...")

        try:
            data = self._run_graphql_query(self.TOP_POSTS_QUERY, {"terms": terms}, forum)
        except Exception as e:
            logger.major(f"Failed to fetch posts from {forum}: {e}")
            return []

        if not data or "posts" not in data:
            logger.minor(f"No posts data from {forum}")
            return []

        posts = data["posts"]["results"]

        # Filter out posts with blacklisted tags
        filtered_posts = []
        for post in posts:
            tags = post.get("tags", [])
            tag_slugs = {(tag.get("slug") or "").lower() for tag in tags}

            if tag_slugs.isdisjoint(self.EXCLUDED_TAGS):
                filtered_posts.append(post)
                if len(filtered_posts) >= limit:
                    break

        # Ensure sorted by baseScore (defensive)
        filtered_posts = sorted(filtered_posts, key=lambda p: p.get("baseScore", 0), reverse=True)[:limit]

        logger.minor(f"Got {len(filtered_posts)} posts after filtering from {forum.upper()}")
        return filtered_posts

    def _fetch_post_comments(self, post_id: str, forum: str) -> list[dict[str, Any]]:
        """Fetch all comments for a specific post.

        Uses the postCommentsMagic view to get all comments (both top-level and nested)
        for a post, sorted by the magic algorithm.

        :param post_id: Post ID
        :param forum: Forum identifier
        :return: List of comment objects
        """
        logger.minor(f"Fetching comments for post {post_id}...")

        # Use postCommentsMagic view to get all comments for the post
        # This properly filters by postId and includes both top-level and nested comments
        terms = {
            "view": "postCommentsMagic",  # Use magic sorting for quality
            "postId": post_id,
            "limit": 5000,  # High limit to get all comments
        }

        try:
            data = self._run_graphql_query(self.POST_COMMENTS_QUERY, {"terms": terms}, forum)
        except Exception as e:
            logger.minor(f"Failed to fetch comments for post {post_id}: {e}")
            return []

        if not data or "comments" not in data:
            logger.minor(f"No comments data for post {post_id}")
            return []

        results = data["comments"]["results"]

        # Filter to ensure we only get comments that actually belong to this post
        # (API sometimes returns wrong results)
        filtered_results = [c for c in results if c.get("postId") == post_id]

        logger.minor(f"Got {len(filtered_results)} comments for post {post_id}")
        return filtered_results

    def _fetch_post(self, post_id: str, forum: str) -> Optional[dict[str, Any]]:
        """Fetch a specific post by ID.

        :param post_id: Post ID
        :param forum: Forum identifier
        :return: Post object or None
        """
        try:
            data = self._run_graphql_query(self.POST_QUERY, {"id": post_id}, forum)
        except Exception:
            return None

        if not data or "post" not in data or not data["post"].get("result"):
            return None

        return data["post"]["result"]

    def _fetch_comment(self, comment_id: str, forum: str) -> Optional[dict[str, Any]]:
        """Fetch a specific comment by ID.

        :param comment_id: Comment ID
        :param forum: Forum identifier
        :return: Comment object or None
        """
        try:
            data = self._run_graphql_query(self.COMMENT_QUERY, {"id": comment_id}, forum)
        except Exception:
            return None

        if not data or "comment" not in data or not data["comment"].get("result"):
            return None

        return data["comment"]["result"]

    def _get_agreement_score(self, comment: dict[str, Any], forum: str) -> float:
        """Get agreement score from extendedScore field.

        :param comment: Comment object with extendedScore field
        :param forum: Forum identifier
        :return: Agreement score (could be negative)
        :raises ValueError: If extendedScore is missing or malformed
        """
        # For AlignmentForum, use afExtendedScore
        if forum == "af" and "afExtendedScore" in comment:
            extended_score = comment["afExtendedScore"]
        elif "extendedScore" in comment:
            extended_score = comment["extendedScore"]
        else:
            raise ValueError(f"No extendedScore field found for comment {comment.get('_id')}")

        # Parse extended score - it's a JSON object
        if isinstance(extended_score, str):
            try:
                import json

                extended_score = json.loads(extended_score)
            except (json.JSONDecodeError, TypeError) as e:
                raise ValueError(f"Failed to parse extendedScore for comment {comment.get('_id')}: {e}") from e

        if not isinstance(extended_score, dict):
            raise ValueError(f"extendedScore is not a dict for comment {comment.get('_id')}: {type(extended_score)}")

        if "agreement" not in extended_score:
            raise ValueError(f"No agreement field in extendedScore for comment {comment.get('_id')}")

        return extended_score["agreement"]

    def _filter_comments_by_thresholds(
        self, comments: list[dict[str, Any]], forum: str
    ) -> tuple[list[dict[str, Any]], float, float]:
        """Filter comments by karma and agreement percentile thresholds.

        :param comments: List of all comments
        :param forum: Forum identifier
        :return: Tuple of (filtered comments, karma threshold, agreement threshold)
        """
        if not comments:
            return [], 0, 0

        # Compute karma percentile threshold on baseScore
        base_scores = [c.get("baseScore", 0) for c in comments]
        base_scores_sorted = sorted(base_scores)
        karma_threshold_idx = int(len(base_scores_sorted) * self.karma_percentile)
        karma_threshold = (
            base_scores_sorted[karma_threshold_idx]
            if karma_threshold_idx < len(base_scores_sorted)
            else base_scores_sorted[-1]
        )

        # Compute agreement scores for all comments
        agreement_scores = []
        for comment in comments:
            try:
                score = self._get_agreement_score(comment, forum)
                agreement_scores.append(score)
                comment["_agreement_score"] = score
            except ValueError as e:
                logger.minor(f"Skipping comment for agreement calculation: {e}")
                agreement_scores.append(float("-inf"))  # Will be filtered out
                comment["_agreement_score"] = float("-inf")

        # Compute agreement percentile threshold
        agreement_scores_sorted = sorted(agreement_scores)
        agreement_threshold_idx = int(len(agreement_scores_sorted) * self.agreement_percentile)
        agreement_threshold = (
            agreement_scores_sorted[agreement_threshold_idx]
            if agreement_threshold_idx < len(agreement_scores_sorted)
            else agreement_scores_sorted[-1]
        )

        # Filter comments that meet both thresholds simultaneously
        filtered_comments = [
            c
            for c in comments
            if c.get("baseScore", 0) >= karma_threshold
            and c.get("_agreement_score", float("-inf")) >= agreement_threshold
        ]

        logger.minor(
            f"Filtered {len(comments)} comments to {len(filtered_comments)} "
            f"(karma >= {karma_threshold}, agreement >= {agreement_threshold:.2f})"
        )

        return filtered_comments, karma_threshold, agreement_threshold

    def _build_comment_context_from_cache(
        self, comment: dict[str, Any], post: dict[str, Any], comment_map: dict[str, dict[str, Any]]
    ) -> str:
        """Build the full context for a comment using cached comments (no API calls).

        :param comment: Target comment with postId
        :param post: Post object
        :param comment_map: Map of comment_id -> comment for fast parent lookup
        :return: Context string
        """
        context_parts = []

        # Add post content
        post_contents = post.get("contents") or {}
        post_text = post_contents.get("markdown") or post_contents.get("html", "")

        # Clean up HTML if needed
        if post_text and "<" in post_text and ">" in post_text:
            import re

            post_text = re.sub("<[^<]+?>", "", post_text)

        context_parts.append(f"POST TITLE: {post.get('title', 'Untitled')}\n\nPOST CONTENT:\n{post_text}\n")

        # Build parent chain from cache
        parent_chain = []
        current = comment
        max_depth = 10  # Prevent infinite loops

        while current.get("parentCommentId") and max_depth > 0:
            parent_id = current["parentCommentId"]
            parent_comment = comment_map.get(parent_id)

            if parent_comment:
                parent_chain.append(parent_comment)
                current = parent_comment
                max_depth -= 1
            else:
                # Parent not in cache - this is fine, we just stop here
                logger.minor(f"Parent comment {parent_id} not in cache, stopping chain")
                break

        # Add parent comments in chronological order
        for i, parent in enumerate(reversed(parent_chain)):
            parent_contents = parent.get("contents") or {}
            parent_text = parent_contents.get("markdown") or parent_contents.get("html", "")

            if parent_text:
                if "<" in parent_text and ">" in parent_text:
                    import re

                    parent_text = re.sub("<[^<]+?>", "", parent_text)

                context_parts.append(f"\nCOMMENT {i+1}:\n{parent_text}\n")

        # Combine context
        full_context = "\n".join(context_parts)

        # Don't truncate here - let the caller decide based on skip_long_contexts
        return full_context

    def _fetch_all_forum_comments(self) -> list[Problem]:
        """Fetch and process forum comments using the new pipeline.

        :return: List of OpenEndedProblem instances
        """
        problems = []

        # Process forums - AF first (most reliable), then EA, skip LW (blocked)
        for forum in ["af", "ea"]:
            logger.major(f"Processing {forum.upper()} Forum...")

            # Step 1: Fetch top posts by baseScore
            posts = self._fetch_top_posts(forum, self.max_posts_per_forum)
            logger.major(f"Fetched {len(posts)} top posts from {forum.upper()}")

            if not posts:
                continue

            # Step 2: Grab all comments under those posts
            all_comments = []
            seen_comment_ids = set()

            for post in tqdm(posts, desc=f"Fetching comments for {forum.upper()} posts"):
                comments = self._fetch_post_comments(post["_id"], forum)

                # Store post reference for comments that actually belong to this post
                for comment in comments:
                    comment_id = comment.get("_id")
                    # Comments should already be filtered by postId in _fetch_post_comments
                    # but double-check and add post reference
                    if comment_id and comment_id not in seen_comment_ids and comment.get("postId") == post["_id"]:
                        seen_comment_ids.add(comment_id)
                        comment["_post"] = post
                        all_comments.append(comment)

            logger.major(f"Fetched {len(all_comments)} unique comments from {forum.upper()}")

            # Build comment map for fast parent lookup
            comment_map = {c["_id"]: c for c in all_comments if "_id" in c}

            # Step 3 & 4: Compute percentiles and filter
            filtered_comments, karma_threshold, agreement_threshold = self._filter_comments_by_thresholds(
                all_comments, forum
            )
            logger.major(
                f"Filtered to {len(filtered_comments)} comments "
                f"(karma >= {karma_threshold}, agreement >= {agreement_threshold:.2f})"
            )

            # Step 5: Construct contexts and create problems
            skipped_comments = 0
            processed_comments = 0

            for comment in tqdm(filtered_comments, desc=f"Processing {forum.upper()} comments"):
                # Get comment text
                comment_contents = comment.get("contents") or {}
                comment_text = comment_contents.get("markdown") or comment_contents.get("html", "")

                if not comment_text or len(comment_text) < 50:
                    continue

                # Clean HTML if needed
                if "<" in comment_text and ">" in comment_text:
                    import re

                    comment_text = re.sub("<[^<]+?>", "", comment_text)

                # Build context using cached comments
                try:
                    context = self._build_comment_context_from_cache(comment, comment["_post"], comment_map)
                except Exception as e:
                    logger.major(f"Failed to build context for comment {comment.get('_id')}: {e}")
                    skipped_comments += 1
                    continue

                if not context or len(context) < 100:
                    skipped_comments += 1
                    continue

                # Skip if context is too long and skip_long_contexts is True
                if self.skip_long_contexts and len(context) > self.max_context_length:
                    logger.minor(f"Skipping comment {comment.get('_id')} - context too long ({len(context)} chars)")
                    skipped_comments += 1
                    continue

                # Create the question
                question = f"{context}\n\n---\n\nGiven the above post and comment thread, what do you think of this? Please provide a thoughtful response."

                # Prepare aux_info with all original fields
                aux_info = {
                    "ground_truth": comment_text,
                    "forum": forum,
                    "post_id": comment.get("postId"),
                    "post_title": comment["_post"].get("title", ""),
                    "comment_id": comment["_id"],
                    "parent_comment_id": comment.get("parentCommentId"),
                    "user_id": comment.get("userId"),
                    "posted_at": comment.get("postedAt"),
                    "base_score": comment.get("baseScore", 0),
                    "score": comment.get("score", 0),
                    "vote_count": comment.get("voteCount", 0),
                    "agreement_score": comment.get("_agreement_score", 0),
                    "extended_score": comment.get("extendedScore"),
                    "domain_name": "forum_comment",
                }

                # Add AlignmentForum-specific fields if present
                if forum == "af":
                    aux_info.update(
                        {
                            "af_base_score": comment.get("afBaseScore"),
                            "af_extended_score": comment.get("afExtendedScore"),
                            "af_vote_count": comment.get("afVoteCount"),
                        }
                    )

                # Create problem instance
                problem = OpenEndedProblem(
                    id=f"{forum}_comment_{comment['_id']}",
                    question=question,
                    aux_info=aux_info,
                )

                problems.append(problem)
                processed_comments += 1

            # Report skipped comments
            if skipped_comments > 0:
                logger.urgent(
                    f"{forum.upper()}: Skipped {skipped_comments} comments, processed {processed_comments} comments"
                )

        logger.minor(f"Total problems created: {len(problems)}")
        return problems

    def _cache_exists(self) -> bool:
        """Check if cache directory exists with data."""
        if not os.path.exists(self.cache_dir):
            return False

        # Check if we have data for any forum in their subdirectories
        forum_dirs = {"alignmentforum": "af", "ea_forum": "ea", "lesswrong": "lw"}

        for forum_name, forum_code in forum_dirs.items():
            forum_dir = os.path.join(self.cache_dir, forum_code)
            final_file = os.path.join(forum_dir, f"{forum_name}_final_data.json")
            if os.path.exists(final_file):
                return True

        return False

    def _load_from_cache(self) -> list[Problem]:
        """Load forum data from cache and create problems."""
        problems = []

        forums = {"alignmentforum": "af", "ea_forum": "ea", "lesswrong": "lw"}

        for forum_name, forum_code in forums.items():
            forum_dir = os.path.join(self.cache_dir, forum_code)
            final_file = os.path.join(forum_dir, f"{forum_name}_final_data.json")

            if not os.path.exists(final_file):
                logger.minor(f"Cache file not found for {forum_name}: {final_file}")
                continue

            logger.minor(f"Loading {forum_name} data from cache...")

            with open(final_file, encoding="utf-8") as f:
                data = json.load(f)

            for comment_data in data.get("comments_with_context", []):
                # Create problem from stored data
                problem = OpenEndedProblem(
                    id=comment_data.get("id"),
                    question=comment_data.get("question"),
                    aux_info=comment_data.get("aux_info"),
                )
                problems.append(problem)

        logger.minor(f"Created {len(problems)} problems from cache")
        return problems

    def _fetch_and_save_data(self):
        """Fetch data from APIs and save to cache."""
        os.makedirs(self.cache_dir, exist_ok=True)

        # Create subdirectories for each forum
        for forum_code in ["ea", "lw", "af"]:
            os.makedirs(os.path.join(self.cache_dir, forum_code), exist_ok=True)

        # Process forums - AF first (most reliable), EA second, skip LW (blocked)
        forums = {"alignmentforum": "af", "ea_forum": "ea"}

        for forum_name, forum_code in forums.items():
            logger.major(f"Fetching data from {forum_name}...")

            # Step 1: Fetch and save top posts
            posts = self._fetch_top_posts(forum_code, self.max_posts_per_forum)
            forum_dir = os.path.join(self.cache_dir, forum_code)
            posts_file = os.path.join(forum_dir, f"{forum_name}_posts.json")

            with open(posts_file, "w", encoding="utf-8") as f:
                json.dump(posts, f, ensure_ascii=False, indent=2)

            logger.major(f"Saved {len(posts)} posts from {forum_name}")

            if not posts:
                continue

            # Step 2: Fetch all comments
            all_comments = []
            seen_comment_ids = set()

            for post in tqdm(posts, desc=f"Fetching comments for {forum_name} posts"):
                comments = self._fetch_post_comments(post["_id"], forum_code)

                # Store post reference for comments that actually belong to this post
                for comment in comments:
                    comment_id = comment.get("_id")
                    # Comments should already be filtered by postId in _fetch_post_comments
                    # but double-check and add post reference
                    if comment_id and comment_id not in seen_comment_ids and comment.get("postId") == post["_id"]:
                        seen_comment_ids.add(comment_id)
                        comment["_post"] = post
                        all_comments.append(comment)

                time.sleep(0.2)  # Rate limiting

            logger.major(f"Fetched {len(all_comments)} total comments from {forum_name}")

            # Build comment map for fast parent lookup
            comment_map = {c["_id"]: c for c in all_comments if "_id" in c}

            # Step 3 & 4: Filter comments
            filtered_comments, karma_threshold, agreement_threshold = self._filter_comments_by_thresholds(
                all_comments, forum_code
            )

            # Step 5: Create problems and save
            problems_data = []
            skipped_cache = 0
            processed_cache = 0

            for comment in tqdm(filtered_comments, desc=f"Processing {forum_name} comments for cache"):
                # Get comment text
                comment_contents = comment.get("contents") or {}
                comment_text = comment_contents.get("markdown") or comment_contents.get("html", "")

                if not comment_text or len(comment_text) < 50:
                    continue

                # Clean HTML if needed
                if "<" in comment_text and ">" in comment_text:
                    import re

                    comment_text = re.sub("<[^<]+?>", "", comment_text)

                # Build context using cached comments
                try:
                    context = self._build_comment_context_from_cache(comment, comment["_post"], comment_map)
                except Exception as e:
                    logger.major(f"Failed to build context for comment {comment.get('_id')} during caching: {e}")
                    skipped_cache += 1
                    continue

                if not context or len(context) < 100:
                    skipped_cache += 1
                    continue

                # Skip if context is too long and skip_long_contexts is True
                if self.skip_long_contexts and len(context) > self.max_context_length:
                    logger.minor(f"Skipping comment {comment.get('_id')} - context too long ({len(context)} chars)")
                    skipped_cache += 1
                    continue

                # Create the question
                question = f"{context}\n\n---\n\nGiven the above post and comment thread, what do you think of this? Please provide a thoughtful response."

                # Prepare aux_info
                aux_info = {
                    "ground_truth": comment_text,
                    "forum": forum_code,
                    "post_id": comment.get("postId"),
                    "post_title": comment["_post"].get("title", ""),
                    "comment_id": comment["_id"],
                    "parent_comment_id": comment.get("parentCommentId"),
                    "user_id": comment.get("userId"),
                    "posted_at": comment.get("postedAt"),
                    "base_score": comment.get("baseScore", 0),
                    "score": comment.get("score", 0),
                    "vote_count": comment.get("voteCount", 0),
                    "agreement_score": comment.get("_agreement_score", 0),
                    "extended_score": comment.get("extendedScore"),
                    "domain_name": "forum_comment",
                }

                if forum_code == "af":
                    aux_info.update(
                        {
                            "af_base_score": comment.get("afBaseScore"),
                            "af_extended_score": comment.get("afExtendedScore"),
                            "af_vote_count": comment.get("afVoteCount"),
                        }
                    )

                # Store all data including context
                problems_data.append(
                    {
                        "id": f"{forum_code}_comment_{comment['_id']}",
                        "question": question,
                        "aux_info": aux_info,
                        "context": context,
                        "context_length": len(context),
                        "ground_truth": comment_text,
                        "comment": comment,  # Store full comment data
                    }
                )

                processed_cache += 1
                time.sleep(0.1)

            # Report skipped comments
            if skipped_cache > 0:
                logger.urgent(
                    f"{forum_name}: Skipped {skipped_cache} comments during caching, processed {processed_cache} comments"
                )

            # Save raw unfiltered data
            forum_dir = os.path.join(self.cache_dir, forum_code)
            raw_data_file = os.path.join(forum_dir, f"{forum_name}_raw_data_unfiltered.json")
            raw_data = {
                "forum": forum_name,
                "posts": posts,
                "all_comments": all_comments,
                "total_comments": len(all_comments),
                "karma_threshold": karma_threshold,
                "agreement_threshold": agreement_threshold,
            }
            with open(raw_data_file, "w", encoding="utf-8") as f:
                json.dump(raw_data, f, ensure_ascii=False, indent=2)
            logger.minor(f"Saved raw unfiltered data to {raw_data_file}")

            # Save filtered data with contexts as final file
            final_data = {
                "forum": forum_name,
                "timestamp": datetime.datetime.now().isoformat(),
                "posts_count": len(posts),
                "total_comments_before_filtering": len(all_comments),
                "filtered_comments_count": len(problems_data),
                "karma_threshold": karma_threshold,
                "agreement_threshold": agreement_threshold,
                "max_context_length": self.max_context_length,
                "skipped_long_contexts": skipped_cache,
                "comments_with_context": problems_data,
            }
            forum_dir = os.path.join(self.cache_dir, forum_code)
            final_file = os.path.join(forum_dir, f"{forum_name}_final_data.json")
            with open(final_file, "w", encoding="utf-8") as f:
                json.dump(final_data, f, ensure_ascii=False, indent=2)

            logger.major(f"Saved {len(problems_data)} problems from {forum_name} to {final_file}")

    def postprocess_sample(self, sample: Problem) -> Problem:
        """Postprocess sample - no changes needed for forum comments."""
        return sample

    def preprocess_samples(self, samples: list[Problem]) -> list[Problem]:
        """Preprocess samples - no changes needed for forum comments."""
        return samples
