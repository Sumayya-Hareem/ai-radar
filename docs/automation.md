# Running without a laptop

GitHub does the work. You approve from Gmail, by replying to an email.

1. **Four mornings a week, from 07:13 (Pakistan time),** GitHub makes one post and emails you the draft, with the slides,
   caption and source links. Tuesday, Thursday and Saturday are AI news for people who build things. Sunday is the weekly
   tool face-off. Other mornings only collect news. GitHub can start late, so it tries again every half hour until 10:43.
2. **You reply to that email:** `approve`, `reject`, `caption: your new text`, `take: your own opinion`, or
   `rewrite: what to change`, such as `rewrite: say this affected only some accounts`. Only an exact answer from the
   repository owner counts. Anything else changes nothing.
   Commenting on the post's GitHub page does the same.
   Every post has a "My take" slide. The AI drafts that line, but it goes out as your opinion, so change it with `take:`
   whenever it is not what you think. Your own line is kept if you ask for a rewrite later.
   If Google's AI is too busy for a rewrite, it is tried again by itself.
3. **The post goes up.** Approved posts are spaced at least 4 hours apart. `approve now` skips the wait.
4. **No answer?** The post is dropped as old news after two days. Nothing is posted without your approval.

## Set it up

In the repository, open **Settings > Secrets and variables > Actions**.

| Kind | Name | Value |
|---|---|---|
| Secret | `GEMINI_API_KEY` | your Gemini key |
| Secret | `INSTAGRAM_TOKEN` | the token from Meta. Leave it out until you have one: approved posts then stay on their page for you to post by hand |
| Variable, optional | `BRAND_HANDLE` | such as `@yourpage`, shown on the last slide |
| Variable, optional | `POSTING_WEEK` | which days have a post, and what kind (default `tue:news, thu:news, sat:news, sun:face-off`) |
| Variable, optional | `POST_GAP_HOURS` | hours between posts (default 4) |
| Variable, optional | `INSTAGRAM_USERNAME` | only if the token covers several accounts |

Then open the **Actions** tab, choose **Make today's post** and press **Run workflow** for a first run.
After adding the Instagram token, run **Check Instagram connection**. It shows which account is connected and posts nothing.
To see what the AI would write right now, run **Try a draft without posting**. The draft appears in the run's log and nowhere else.
To try the emails, run **Send a practice email** and reply to it. A practice reply can never post anything.

## What it picks

- **News days:** something that changes what people can build with AI, what it costs, what breaks or what is safe.
  Funding rounds, lawsuits and lab papers are left out.
- **Quantum:** only a big story, in place of a normal news post, and at most once every four weeks.
- **Face-off:** two to four tools for the same job, from the last 45 days of news. If no fair comparison is possible, that
  Sunday gets a news post instead.
- A day with nothing strong enough has no post.

## Good to know

- **Email replies become public comments** on the post's page, so write only the answer. GitHub hides email addresses
  and removes most signatures.
- **Do not forward the draft emails.** Their reply address is private to you: a reply sent to it counts as yours.
- The emails go to the address set in GitHub under **Settings > Notifications**.
- **The repository has to be public.** Instagram downloads the slides from a public address, and GitHub only gives public
  repositories one. Drafts are therefore visible to anyone who looks. Secrets stay hidden either way.
- The `state` branch holds the slides and the list of stories already used. Do not delete it.
- GitHub pauses schedules in a public repository after 60 days without activity. If the posts stop, open the Actions
  tab and enable the workflow again.
- If Instagram's token expires, the issue says so. Make a new token and update the secret.
- Run **Make today's post** again after rejecting a post to get a replacement.
