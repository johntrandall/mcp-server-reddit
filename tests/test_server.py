"""Tests for mcp-server-reddit server logic."""

from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from mcp_server_reddit.server import RedditServer, SubredditInfo, Comment


class TestGetSubredditInfo:
    """Test get_subreddit_info with normal and fallback paths."""

    def _make_server_with_mock_client(self):
        """Create a RedditServer with a mocked redditwarp client."""
        with patch.object(RedditServer, '__init__', lambda self: None):
            server = RedditServer()
            server.client = MagicMock()
            return server

    def test_normal_path(self):
        """Returns SubredditInfo when redditwarp model construction succeeds."""
        server = self._make_server_with_mock_client()

        mock_subr = MagicMock()
        mock_subr.name = 'python'
        mock_subr.subscriber_count = 1200000
        mock_subr.public_description = 'News about Python'
        server.client.p.subreddit.fetch_by_name.return_value = mock_subr

        result = server.get_subreddit_info('python')

        assert isinstance(result, SubredditInfo)
        assert result.name == 'python'
        assert result.subscriber_count == 1200000
        assert result.description == 'News about Python'

    def test_fallback_on_keyerror(self):
        """Falls back to raw API when redditwarp raises KeyError.

        This happens when Reddit removes fields from the API response
        that redditwarp expects (e.g. active_user_count).
        """
        server = self._make_server_with_mock_client()

        # Simulate redditwarp KeyError during model construction
        server.client.p.subreddit.fetch_by_name.side_effect = KeyError('active_user_count')

        # Mock the raw API fallback
        server.client.request.return_value = {
            'data': {
                'display_name': 'python',
                'subscribers': 1200000,
                'public_description': 'News about Python',
            }
        }

        result = server.get_subreddit_info('python')

        assert isinstance(result, SubredditInfo)
        assert result.name == 'python'
        assert result.subscriber_count == 1200000
        assert result.description == 'News about Python'
        server.client.request.assert_called_once_with('GET', '/r/python/about')

    def test_fallback_with_missing_fields(self):
        """Fallback handles missing fields gracefully with defaults."""
        server = self._make_server_with_mock_client()
        server.client.p.subreddit.fetch_by_name.side_effect = KeyError('active_user_count')

        # Minimal API response — missing optional fields
        server.client.request.return_value = {
            'data': {}
        }

        result = server.get_subreddit_info('test_sub')

        assert result.name == 'test_sub'  # falls back to argument
        assert result.subscriber_count == -1  # default
        assert result.description is None

    def test_non_keyerror_exceptions_propagate(self):
        """Non-KeyError exceptions are not caught by the fallback."""
        server = self._make_server_with_mock_client()
        server.client.p.subreddit.fetch_by_name.side_effect = ConnectionError('network down')

        with pytest.raises(ConnectionError):
            server.get_subreddit_info('python')


def _make_comment_node(comment_id, body, children=None):
    """Build a mock comment-tree node with the shape redditwarp returns."""
    node = MagicMock()
    node.value.id36 = comment_id
    node.value.author_display_name = 'tester'
    node.value.body = body
    node.value.score = 1
    node.children = children or []
    return node


def _make_server():
    with patch.object(RedditServer, '__init__', lambda self: None):
        server = RedditServer()
        server.client = MagicMock()
        return server


class TestCommentDepth:
    """Regression tests: comment_depth must propagate to the recursion limit.

    The bug: get_post_content accepted comment_depth but called
    get_post_comments without it, so _build_comment_tree always used its
    default depth=3 — silently truncating deeper threads.
    """

    def _build_5_level_chain(self):
        """Returns the root of a 5-level-deep linear comment chain."""
        leaf = _make_comment_node('c5', 'level 5')
        c4 = _make_comment_node('c4', 'level 4', [leaf])
        c3 = _make_comment_node('c3', 'level 3', [c4])
        c2 = _make_comment_node('c2', 'level 2', [c3])
        c1 = _make_comment_node('c1', 'level 1', [c2])
        return c1

    def _depth_of(self, comment: Comment) -> int:
        depth = 1
        node = comment
        while node.replies:
            depth += 1
            node = node.replies[0]
        return depth

    def test_get_post_comments_default_depth_is_3(self):
        server = _make_server()
        tree = MagicMock()
        tree.children = [self._build_5_level_chain()]
        server.client.p.comment_tree.fetch.return_value = tree

        result = server.get_post_comments('postid')

        assert len(result) == 1
        assert self._depth_of(result[0]) == 3

    def test_get_post_comments_respects_depth_arg(self):
        server = _make_server()
        tree = MagicMock()
        tree.children = [self._build_5_level_chain()]
        server.client.p.comment_tree.fetch.return_value = tree

        result = server.get_post_comments('postid', limit=10, depth=5)

        assert len(result) == 1
        assert self._depth_of(result[0]) == 5

    def test_get_post_content_propagates_comment_depth(self):
        """The original bug: depth got dropped on the way to get_post_comments."""
        server = _make_server()
        with patch.object(server, '_build_post'), \
             patch.object(server, 'get_post_comments', return_value=[]) as mock_get_comments, \
             patch('mcp_server_reddit.server.PostDetail'):
            server.get_post_content('postid', comment_limit=7, comment_depth=5)

        mock_get_comments.assert_called_once_with('postid', 7, 5)
