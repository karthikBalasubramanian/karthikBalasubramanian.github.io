#!/usr/bin/env ruby
#
# Check for changed posts (from chirpy-starter). Skipped when there is no git
# history, e.g. inside the local Docker build where .git is not copied.

Jekyll::Hooks.register :posts, :post_init do |post|
  next unless system('git', 'rev-parse', '--is-inside-work-tree', out: File::NULL, err: File::NULL)

  commit_num = IO.popen(['git', 'rev-list', '--count', 'HEAD', '--', post.path], &:read)

  if commit_num.to_i > 1
    lastmod_date = IO.popen(['git', 'log', '-1', '--pretty=%ad', '--date=iso', '--', post.path], &:read)
    post.data['last_modified_at'] = lastmod_date
  end
end
